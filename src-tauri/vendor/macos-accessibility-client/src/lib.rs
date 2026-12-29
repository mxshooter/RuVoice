//! Patched fork of `macos-accessibility-client` 0.0.1 for RuVoice.
//!
//! macOS 27.3 changed the Accessibility privacy pane: apps can no longer be
//! added by hand ("+"); they appear in Privacy & Security → Accessibility only
//! after they ask for an *accessibility designation*. Per the macOS 27.3 SDK
//! (`AXUIElement.h`), a prompt must now include
//! `kAXTrustedCheckOptionTargetBundleIdentifier` set to
//! `kAXTrustedCheckTargetAllApplications` (or a list of target bundle ids).
//! Passing only `kAXTrustedCheckOptionPrompt` (as upstream 0.0.1 does) shows no
//! dialog at all, so the app never appears in the list.
//!
//! The two new constants only exist in the macOS 27.3 SDK, so linking them
//! statically would make the binary fail to link on older SDKs (including
//! macos-26 CI runners). They are therefore resolved at runtime via `dlsym`;
//! when they are unavailable we fall back to the upstream prompt-only dict —
//! the prompt shows the old single switch, which is all older macOS knows.
#![allow(non_snake_case)]

/// Raw C-bindings for Apple's accessibility API.
pub mod raw {
    use core_foundation::string::CFStringRef;
    use core_foundation_sys::base::Boolean;
    use core_foundation_sys::dictionary::CFDictionaryRef;

    extern "C" {
        pub static kAXTrustedCheckOptionPrompt: CFStringRef;
        pub fn AXIsProcessTrusted() -> Boolean;
        pub fn AXIsProcessTrustedWithOptions(theDict: CFDictionaryRef) -> Boolean;
    }
}

use core_foundation::string::CFStringRef;

/// Resolve the two macOS 27.3+ designation constants at runtime.
///
/// Returns `(kAXTrustedCheckOptionTargetBundleIdentifier,
/// kAXTrustedCheckTargetAllApplications)`, or `None` when they are absent
/// (old SDK/runtime).
fn new_designation_constants() -> Option<(CFStringRef, CFStringRef)> {
    unsafe {
        let framework = std::ffi::CString::new(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices",
        )
        .unwrap();
        let handle = libc::dlopen(framework.as_ptr(), libc::RTLD_LAZY);
        if handle.is_null() {
            return None;
        }
        let p_option = libc::dlsym(
            handle,
            b"kAXTrustedCheckOptionTargetBundleIdentifier\0".as_ptr() as *const libc::c_char,
        );
        let p_all = libc::dlsym(
            handle,
            b"kAXTrustedCheckTargetAllApplications\0".as_ptr() as *const libc::c_char,
        );
        if p_option.is_null() || p_all.is_null() {
            return None;
        }
        // Extern statics: the symbol points at storage holding the CFStringRef.
        let option = *(p_option as *const CFStringRef);
        let all = *(p_all as *const CFStringRef);
        if option.is_null() || all.is_null() {
            return None;
        }
        Some((option, all))
    }
}

/// Wrapped bindings to Apple's accessibility client API.
pub mod accessibility {
    use core_foundation::base::TCFType;
    use core_foundation::boolean::CFBoolean;
    use core_foundation::dictionary::CFDictionary;
    use core_foundation::string::CFString;

    use crate::raw::{
        kAXTrustedCheckOptionPrompt, AXIsProcessTrusted, AXIsProcessTrustedWithOptions,
    };

    /// Checks whether this application is a trusted accessibility client.
    pub fn application_is_trusted() -> bool {
        unsafe { AXIsProcessTrusted() != 0 }
    }

    /// Shows the system prompt asking to allow accessibility control, then
    /// returns the (asynchronous) current trust state.
    ///
    /// Asks for the "all applications" accessibility designation on macOS 27.3+ —
    /// a dictation app needs the global hotkey and text pasting in any app.
    /// On older macOS (or when the new symbols cannot be resolved) it falls back
    /// to the prompt-only dict, which shows the single access switch.
    pub fn application_is_trusted_with_prompt() -> bool {
        unsafe {
            let option_prompt = CFString::wrap_under_get_rule(kAXTrustedCheckOptionPrompt);
            let prompt = CFBoolean::true_value();

            let dict = match crate::new_designation_constants() {
                Some((option_targets, all_applications)) => {
                    let targets = CFString::wrap_under_get_rule(option_targets);
                    let all = CFString::wrap_under_get_rule(all_applications);
                    CFDictionary::from_CFType_pairs(&[
                        (option_prompt.as_CFType(), prompt.as_CFType()),
                        (targets.as_CFType(), all.as_CFType()),
                    ])
                }
                None => CFDictionary::from_CFType_pairs(&[(
                    option_prompt.as_CFType(),
                    prompt.as_CFType(),
                )]),
            };
            AXIsProcessTrustedWithOptions(dict.as_concrete_TypeRef()) != 0
        }
    }

    /// macOS 27.3+: true only when the grant covers every application
    /// ("Control Your Entire Mac and All Apps" in System & App Protection
    /// Override). A grant limited to chosen apps still passes
    /// `AXIsProcessTrusted`, so use this check to tell them apart.
    ///
    /// Falls back to `application_is_trusted()` when the macOS 27.3 symbols
    /// cannot be resolved — on older macOS a trusted grant is effectively
    /// all-applications anyway.
    pub fn application_is_trusted_for_all_applications() -> bool {
        match crate::new_designation_constants() {
            Some((option_targets, all_applications)) => unsafe {
                let targets = CFString::wrap_under_get_rule(option_targets);
                let all = CFString::wrap_under_get_rule(all_applications);
                let dict = CFDictionary::from_CFType_pairs(&[(
                    targets.as_CFType(),
                    all.as_CFType(),
                )]);
                AXIsProcessTrustedWithOptions(dict.as_concrete_TypeRef()) != 0
            },
            None => application_is_trusted(),
        }
    }
}
