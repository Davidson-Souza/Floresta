use std::env;

fn main() {
    println!("cargo:rerun-if-changed=native");
    let destination = cmake::Config::new("native")
        .profile("Release")
        .define("CMAKE_INSTALL_LIBDIR", "lib")
        .build();
    println!(
        "cargo:rustc-link-search=native={}/lib",
        destination.display()
    );
    println!("cargo:rustc-link-lib=static=floresta_ultrafast");
    println!("cargo:rustc-link-lib=static=fastsecp256k1");
    let target = env::var("TARGET").expect("Cargo provides TARGET");
    if target.contains("apple") {
        println!("cargo:rustc-link-lib=c++");
        println!("cargo:rustc-link-lib=framework=Security");
        println!("cargo:rustc-link-lib=framework=CoreFoundation");
    } else if target.contains("android") {
        // Android's NDK uses libc++; pthread symbols are part of Bionic libc.
        println!("cargo:rustc-link-lib=c++_shared");
    } else if target.contains("windows") {
        println!("cargo:rustc-link-lib=bcrypt");
        if target.contains("gnu") {
            println!("cargo:rustc-link-lib=stdc++");
        }
    } else {
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=pthread");
        println!("cargo:rustc-link-lib=atomic");
    }
}
