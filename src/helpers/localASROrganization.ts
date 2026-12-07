import { registryData as modelData } from "../models/registryData.js";

const catalog = (): typeof modelData.parakeetModels => modelData.parakeetModels;
// OpenWhispr leads: it is the recommended local route, so it is the first tab everywhere.
export const LOCAL_ASR_ORGANIZATIONS = [
  { id: "openwhispr", name: "OpenWhispr" },
  { id: "oruk", name: "Oruk" },
  { id: "whisper", name: "OpenAI" },
  { id: "nvidia", name: "NVIDIA" },
  { id: "cohere", name: "Cohere" },
];

export function getASRModelOrganization(modelId: string): string {
  return (
    catalog()[modelId]?.organization?.id ||
    (catalog()[modelId]?.modelType === "cohere-transcribe" ? "cohere" : "nvidia")
  );
}

// Organization labels are separate from the existing installation/IPC backend.
export function getSelectedASROrganization(backend: string, modelId: string): string {
  if (!backend) return LOCAL_ASR_ORGANIZATIONS[0].id;
  return backend === "nvidia"
    ? modelId
      ? getASRModelOrganization(modelId)
      : LOCAL_ASR_ORGANIZATIONS[0].id
    : backend;
}

export function usesParakeetManager(organizationId: string): boolean {
  return (
    organizationId === "openwhispr" ||
    organizationId === "oruk" ||
    organizationId === "nvidia" ||
    organizationId === "cohere"
  );
}
