## Command line utility

This is a simple cli utility to interact with your node. To run it, just call

```bash
floresta-cli help # this will show all the available options
floresta-cli help <command> # this will show the help for the command including the usage and description
floresta-cli [<options>] <command> <args> #general command usage
```

### Authentication

By default, `floresta-cli` logs in with the cookie file `florestad` writes at start, `~/.floresta/.cookie` on mainnet or `~/.floresta/<network>/.cookie` otherwise. If `florestad` runs with a custom `--data-dir` or `--rpc-cookie-file`, pass the same flag here.

To use a password instead, pass `--rpc-user` and `--rpc-password`.

See [auth.md](../../doc/rpc/auth.md) for all auth modes.

We also have `man pages` that can be generated using the instructions outlined [here](../../doc/rpc_man/README.md).