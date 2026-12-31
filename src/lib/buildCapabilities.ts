import { invoke } from "@tauri-apps/api/core";
import type { BuildCapabilities } from "../types";

export const DEFAULT_BUILD_CAPABILITIES: BuildCapabilities = {
  profile: "lite",
  localWhisper: false,
  streamingStt: false,
  rawRecorder: false,
};

/**
 * Query compiled Cargo feature flags from Rust (`get_build_capabilities`).
 * Falls back cleanly to `DEFAULT_BUILD_CAPABILITIES` in Vitest or browser preview.
 */
export async function fetchBuildCapabilities(): Promise<BuildCapabilities> {
  try {
    const res = await invoke<Partial<BuildCapabilities>>(
      "get_build_capabilities"
    );
    if (!res || typeof res !== "object") {
      return DEFAULT_BUILD_CAPABILITIES;
    }
    return {
      profile:
        res.profile === "full" || res.profile === "custom"
          ? res.profile
          : "lite",
      localWhisper: Boolean(res.localWhisper),
      streamingStt: Boolean(res.streamingStt),
      rawRecorder: Boolean(res.rawRecorder),
    };
  } catch {
    return DEFAULT_BUILD_CAPABILITIES;
  }
}
