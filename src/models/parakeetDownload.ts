import type { ParakeetModelInfo } from "./ModelRegistry";

export function parakeetDownloadSpace(
  bytes: number,
  modelType: ParakeetModelInfo["modelType"],
  archiveFactor: number
): number {
  // Bundle files move into place on the same disk. Cohere v2 unpacks compressed
  // weights to ~1.5-1.7x their packed size, and each packed file stays until its
  // unpacked copy is written (about 2.4x at peak for both Nano and 2B).
  // Archives coexist with their extracted weights.
  if (modelType === "qwen3-asr") return bytes * 1.01;
  if (modelType === "cohere-transcribe-v2") return bytes * 2.5;
  return bytes * archiveFactor;
}
