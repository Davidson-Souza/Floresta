use std::ffi::c_int;
use std::ffi::c_void;
use std::ptr::NonNull;

use crate::MAX_BATCH_SIZE;
use crate::SignatureCheck;
use crate::VerificationBackend;
use crate::VerificationError;
use crate::VerificationResult;

#[repr(C)]
struct NativeCheck {
    kind: u8,
    message: [u8; 32],
    signature: [u8; 64],
    public_key: [u8; 33],
}

unsafe extern "C" {
    fn floresta_ultrafast_create() -> *mut c_void;
    fn floresta_ultrafast_destroy(context: *mut c_void);
    fn floresta_ultrafast_verify(
        context: *mut c_void,
        checks: *const NativeCheck,
        count: usize,
        results: *mut u8,
    ) -> c_int;
}

// Called only by the patched native batch routine with a live 32-byte stack
// buffer. No panic crosses the C boundary; randomness failure is a status.
#[unsafe(no_mangle)]
unsafe extern "C" fn floresta_ultrafast_random(output: *mut u8, length: usize) -> c_int {
    if output.is_null() || length != 32 {
        return 1;
    }
    // SAFETY: the native call site supplies its writable 32-byte local array.
    let buffer = unsafe { std::slice::from_raw_parts_mut(output, length) };
    match getrandom::fill(buffer) {
        Ok(()) => 0,
        Err(_) => 1,
    }
}

/// A single-worker CPU context with reusable native batch storage.
///
/// Construct through [`crate::BatchVerifier::new`] for normal use. The context is
/// movable between threads but is never shared or concurrently entered.
pub struct CpuBackend {
    context: NonNull<c_void>,
    checks: Vec<NativeCheck>,
}

// SAFETY: the C++ context owns only vectors, has no thread affinity, and is
// exclusively accessed through &mut self. Native algorithm caches are upstream
// thread_local storage, not references retained by this context.
unsafe impl Send for CpuBackend {}

impl CpuBackend {
    pub fn new() -> Result<Self, VerificationError> {
        // SAFETY: no input pointers; exceptions are caught at the C++ boundary.
        let context = NonNull::new(unsafe { floresta_ultrafast_create() })
            .ok_or(VerificationError::NativeFailure)?;
        Ok(Self {
            context,
            checks: Vec::with_capacity(MAX_BATCH_SIZE),
        })
    }
}

impl Drop for CpuBackend {
    fn drop(&mut self) {
        // SAFETY: this context came from create and has exactly one owner.
        unsafe { floresta_ultrafast_destroy(self.context.as_ptr()) };
    }
}

impl VerificationBackend for CpuBackend {
    fn verify(&mut self, checks: &[SignatureCheck]) -> VerificationResult {
        if checks.len() > MAX_BATCH_SIZE {
            return Err(VerificationError::NativeFailure);
        }
        self.checks.clear();
        for check in checks {
            self.checks.push(match check {
                SignatureCheck::Ecdsa {
                    message,
                    signature,
                    public_key,
                } => NativeCheck {
                    kind: 0,
                    message: *message,
                    signature: *signature,
                    public_key: *public_key,
                },
                SignatureCheck::Schnorr {
                    message,
                    signature,
                    public_key,
                } => {
                    let mut key = [0; 33];
                    key[..32].copy_from_slice(public_key);
                    NativeCheck {
                        kind: 1,
                        message: *message,
                        signature: *signature,
                        public_key: key,
                    }
                }
            });
        }
        let mut outcomes = vec![false; checks.len()];
        // SAFETY: NativeCheck is repr(C), matches the shim's byte-only 130-byte
        // struct, and both buffers contain count elements. The shim writes only
        // 0 or 1 (valid Rust bool representations), including on error paths.
        // The exclusive context borrow prevents concurrent native access.
        let status = unsafe {
            floresta_ultrafast_verify(
                self.context.as_ptr(),
                self.checks.as_ptr(),
                checks.len(),
                outcomes.as_mut_ptr().cast::<u8>(),
            )
        };
        if status == 0 {
            Ok(outcomes)
        } else {
            Err(VerificationError::NativeFailure)
        }
    }
}
