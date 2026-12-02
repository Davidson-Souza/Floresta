// SPDX-License-Identifier: MIT OR Apache-2.0

//! This is a modular-(ish) utreexo powered wallet backend and fully validating node, it's
//! developed as an experiment to showcase utreexo. This wallet also comes with an Electrum
//! server out-of-the-box, for people to try out with their favorite wallet.
//! This codebase consists of three main parts: a blockchain backend, that gets all information
//! we need from the network. An Electrum Server that talks full Electrum protocol and can be
//! used with any wallet that understands this protocol. Finally, it has the `AddressCache`,
//! a watch-only wallet that keeps track of your wallet's transactions.

// Coding conventions (lexicographically sorted)
#![deny(arithmetic_overflow)]
#![deny(clippy::all)]
#![deny(missing_docs)]
#![deny(non_camel_case_types)]
#![deny(non_snake_case)]
#![deny(non_upper_case_globals)]

mod cli;
#[cfg(unix)]
mod daemonize;
mod logger;

use std::env;
use std::fs;
use std::path::Path;
use std::path::PathBuf;
use std::process::exit;
use std::sync::Arc;
use std::time::Duration;

use bitcoin::Network;
use clap::Parser;
use cli::Cli;
use floresta_node::Config;
use floresta_node::Florestad;
use tokio::sync::RwLock;
use tokio::time::sleep;
use tokio::time::timeout;
use tracing::Level;
use tracing::info;

#[cfg(unix)]
use crate::daemonize::Daemon;
use crate::logger::resolve_log_file;
use crate::logger::start_logger;

fn main() {
    let params = Cli::parse();
    params.validate();

    // If not provided, defaults to `$HOME/.floresta`.
    // Uses a subdirectory for non-mainnet networks.
    let datadir = datadir_path(params.data_dir, params.network);

    // Create the data directory if it doesn't exist
    fs::create_dir_all(&datadir).unwrap_or_else(|e| {
        eprintln!("Could not create data dir {datadir:?}: {e}");
        exit(1);
    });

    // Resolved before `datadir` is moved into the config below.
    let log_file = resolve_log_file(params.no_log_file, params.log_file.as_ref(), &datadir);

    let config = Config {
        datadir,
        disable_dns_seeds: !params.connect.is_empty() || params.disable_dns_seeds,
        network: params.network,
        debug: params.debug,
        cfilters: !params.no_cfilters,
        proxy: params.proxy,
        assume_utreexo: !params.no_assume_utreexo,
        connect: params.connect,
        wallet_xpub: params.wallet_xpub,
        config_file: params.config_file,
        #[cfg(unix)]
        log_to_stdout: !params.daemon,
        #[cfg(not(unix))]
        log_to_stdout: true,
        log_file,
        assume_valid: params.assume_valid,
        #[cfg(feature = "experimental-script")]
        experimental_script: params.experimental_script,
        #[cfg(feature = "zmq-server")]
        zmq_address: params.zmq_address,
        #[cfg(feature = "json-rpc")]
        json_rpc_address: params.rpc_address,
        #[cfg(feature = "json-rpc")]
        rpc_user: params.rpc_user,
        #[cfg(feature = "json-rpc")]
        rpc_password: params.rpc_password,
        #[cfg(feature = "json-rpc")]
        rpc_auth: params.rpc_auth,
        #[cfg(feature = "json-rpc")]
        rpc_cookie_file: params.rpc_cookie_file,
        #[cfg(feature = "json-rpc")]
        no_rpc_cookie_file: params.no_rpc_cookie_file,
        generate_cert: params.generate_cert,
        wallet_descriptor: params.wallet_descriptor,
        filters_start_height: params.filters_start_height,
        user_agent: env!("USER_AGENT").to_owned(),
        assumeutreexo_value: None,
        electrum_address: params.electrum_address,
        enable_electrum_tls: params.enable_electrum_tls,
        electrum_address_tls: params.electrum_address_tls,
        tls_cert_path: params.tls_cert_path,
        tls_key_path: params.tls_key_path,
        allow_v1_fallback: params.allow_v1_fallback,
        backfill: !params.no_backfill,
        #[cfg(feature = "json-rpc")]
        disable_rpc: params.disable_rpc,
        disable_electrum: params.disable_electrum,
        #[cfg(feature = "zmq-server")]
        disable_zmq: params.disable_zmq,
    };

    // Warned before forking, while stderr is still attached to the terminal.
    // Daemon mode turns stdout logging off, so opting out of the file as well
    // leaves the node logging nowhere.
    #[cfg(unix)]
    if params.daemon && config.log_file.is_none() {
        eprintln!(
            "Warning: --daemon disables logging to stdout, so combining it with --no-log-file \
             leaves no logs at all."
        );
    }

    #[cfg(unix)]
    if params.daemon {
        let mut daemon = Daemon::new(&config.datadir);
        if let Some(pid_file) = params.pid_file {
            daemon = daemon.pid_file(pid_file);
        }

        daemon.fork().expect("failed to daemonize");
    }

    let log_level = match config.debug {
        true => Level::DEBUG,
        false => Level::INFO,
    };

    // The guard must stay alive until the end of `main` to flush file logs when dropped.
    let _logger_guard = start_logger(config.log_file.as_ref(), config.log_to_stdout, log_level)
        .unwrap_or_else(|e| {
            let path = config.log_file.as_deref().unwrap_or(Path::new(""));
            eprintln!("Could not open log file {}: {e}", path.display());
            exit(1);
        });

    let _rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_keep_alive(Duration::from_secs(60))
        .thread_name("florestad")
        .build()
        .unwrap();

    let signal = Arc::new(RwLock::new(false));
    let _signal = signal.clone();

    _rt.spawn(async move {
        // This is used to signal the runtime to stop gracefully.
        // It will be set to true when we receive a Ctrl-C or a stop signal.
        tokio::signal::ctrl_c().await.unwrap();
        let mut sig = signal.write().await;
        *sig = true;
    });

    let florestad = Florestad::from(config);
    _rt.block_on(async {
        florestad.start().await.unwrap_or_else(|e| {
            eprintln!("Failed to start florestad: {e}");
            exit(1);
        });

        // wait for shutdown
        loop {
            if florestad.should_stop().await || *_signal.read().await {
                info!("Stopping Floresta");
                florestad.stop().await;
                let _ = timeout(Duration::from_secs(10), florestad.wait_shutdown()).await;
                break;
            }

            sleep(Duration::from_secs(5)).await;
        }
    });

    // Drop `florestad` and the runtime.
    // They are dropped outside the async block to avoid a nested
    // drop of the runtime due to the RPC server, which panics.
    drop(florestad);
    drop(_rt);
    // Flush logs to the file system when dropped.
    drop(_logger_guard);
}

// TODO: Use floresta_common::data_subdir once a release containing
// https://github.com/getfloresta/Floresta/pull/1348 is available.
/// Data-directory subdirectory for `network`, or `None` for mainnet (which sits
/// at the datadir root). Mirrors Bitcoin Core's `<datadir>/[<net>/]` layout.
fn data_subdir(network: Network) -> Option<&'static str> {
    match network {
        Network::Bitcoin => None,
        Network::Signet => Some("signet"),
        Network::Testnet => Some("testnet3"),
        Network::Testnet4 => Some("testnet4"),
        Network::Regtest => Some("regtest"),
    }
}

/// Assemble the data directory [`PathBuf`] for the given [`Network`].
///
/// The data directory path is determined in this order:
/// - If `base_dir` is provided, it is used as-is.
/// - If `base_dir` is not provided and the `$HOME` environment
///   variable is set, `$HOME/.floresta` is used.
/// - If `base_dir` is not provided and the `$HOME` environment
///   variable is not set, the current directory is used.
///
/// For non-mainnet networks, the data directory is suffixed with
/// the network name (e.g. `<base_dir>/signet`).
///
/// Paths with redundant slashes are automatically normalized.
fn datadir_path(base_dir: Option<impl AsRef<Path>>, network: Network) -> PathBuf {
    let mut base_dir = base_dir
        .map(|p| {
            let s = p.as_ref().to_string_lossy().replace('\\', "/");
            Path::new(&s).components().collect::<PathBuf>()
        })
        .unwrap_or_else(|| {
            dirs::home_dir()
                .unwrap_or_else(|| PathBuf::from("."))
                .join(".floresta")
        });

    if let Some(subdir) = data_subdir(network) {
        base_dir.push(subdir);
    }
    base_dir
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    /// Test that `datadir_path` returns the expected path for the given [`Network`].
    fn test_data_dir_path() {
        // (<input path>, <normalized path>)
        let paths: &[(&str, &str)] = &[
            ("path/to/dir", "path/to/dir"),
            ("path/to/dir/", "path/to/dir"),
            ("path///", "path"),
            ("path//to//dir//", "path/to/dir"),
            ("path\\to\\dir", "path/to/dir"),
        ];
        let networks: &[(Network, Option<&str>)] = &[
            (Network::Bitcoin, None),
            (Network::Signet, Some("signet")),
            (Network::Testnet, Some("testnet3")),
            (Network::Testnet4, Some("testnet4")),
            (Network::Regtest, Some("regtest")),
        ];

        for &(input_path, normalized_path) in paths {
            for &(network, suffix) in networks {
                let expected_path = match suffix {
                    Some(s) => PathBuf::from(normalized_path).join(s),
                    None => PathBuf::from(normalized_path),
                };
                assert_eq!(datadir_path(Some(input_path), network), expected_path);
            }
        }

        // Default path when none is provided
        let default_expected = dirs::home_dir()
            .unwrap_or(PathBuf::from("."))
            .join(".floresta");

        assert_eq!(
            datadir_path(None::<&str>, Network::Bitcoin),
            default_expected
        );
    }
}
