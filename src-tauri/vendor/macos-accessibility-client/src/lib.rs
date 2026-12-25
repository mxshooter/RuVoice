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
#![allow(non_snake_case)]

/// Raw C-bindings for Apple's accessibility API.
pub mod raw {
    use core_foundation::string::CFStringRef;
    use core_foundation_sys::base::Boolean;
    use core_foundation_sys::dictionary::CFDictionaryRef;

    extern "C" {
        pub static kAXTrustedCheckOptionPrompt: CFStringRef;
        /// macOS 27.3+: target application(s) the process asks to control.
        pub static kAXTrustedCheckOptionTargetBundleIdentifier: CFStringRef;
        /// macOS 27.3+: value for `kAXTrustedCheckOptionTargetBundleIdentifier`
        /// meaning "all applications".
        pub static kAXTrustedCheckTargetAllApplications: CFStringRef;

        pub fn AXIsProcessTrusted() -> Boolean;
        pub fn AXIsProcessTrustedWithOptions(theDict: CFDictionaryRef) -> Boolean;
    }
}

/// Wrapped bindings to Apple's accessibility client API.
pub mod accessibility {
    use core_foundation::base::TCFType;
    use core_foundation::boolean::CFBoolean;
    use core_foundation::dictionary::CFDictionary;
    use core_foundation::string::CFString;

    use crate::raw::{
        kAXTrustedCheckOptionPrompt, kAXTrustedCheckOptionTargetBundleIdentifier,
        kAXTrustedCheckTargetAllApplications, AXIsProcessTrusted, AXIsProcessTrustedWithOptions,
    };

    /// Checks whether this application is a trusted accessibility client.
    pub fn application_is_trusted() -> bool {
        unsafe { AXIsProcessTrusted() != 0 }
    }

    /// Shows the system prompt asking to allow accessibility control, then
    /// returns the (asynchronous) current trust state.
    ///
    /// Asks for the "all applications" accessibility designation — a dictation
    /// app needs the global hotkey and text pasting in any app.
    pub fn application_is_trusted_with_prompt() -> bool {
        unsafe {
            let option_prompt = CFString::wrap_under_get_rule(kAXTrustedCheckOptionPrompt);
            let option_targets =
                CFString::wrap_under_get_rule(kAXTrustedCheckOptionTargetBundleIdentifier);
            let all_applications =
                CFString::wrap_under_get_rule(kAXTrustedCheckTargetAllApplications);
            let prompt = CFBoolean::true_value();

            let dict = CFDictionary::from_CFType_pairs(&[
                (option_prompt.as_CFType(), prompt.as_CFType()),
                (option_targets.as_CFType(), all_applications.as_CFType()),
            ]);
            AXIsProcessTrustedWithOptions(dict.as_concrete_TypeRef()) != 0
        }
    }

    /// macOS 27.3+: true only when the grant covers every application
    /// ("Control Your Entire Mac and All Apps" in System & App Protection
    /// Override). A grant limited to chosen apps still passes
    /// `AXIsProcessTrusted`, so use this check to tell them apart.
    pub fn application_is_trusted_for_all_applications() -> bool {
        unsafe {
            let option_targets =
                CFString::wrap_under_get_rule(kAXTrustedCheckOptionTargetBundleIdentifier);
            let all_applications =
                CFString::wrap_under_get_rule(kAXTrustedCheckTargetAllApplications);
            let dict = CFDictionary::from_CFType_pairs(&[(
                option_targets.as_CFType(),
                all_applications.as_CFType(),
            )]);
            AXIsProcessTrustedWithOptions(dict.as_concrete_TypeRef()) != 0
        }
    }
}
