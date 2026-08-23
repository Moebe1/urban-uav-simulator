export type TypeGpuImporter = () => Promise<unknown>

const importTypeGpu: TypeGpuImporter = () => import('typegpu')

export async function loadTypeGpu(importer: TypeGpuImporter = importTypeGpu): Promise<unknown | null> {
  try {
    return await importer()
  } catch {
    return null
  }
}

export function loadTypeGpuWhenAvailable(): Promise<unknown | null> {
  return 'gpu' in navigator ? loadTypeGpu() : Promise.resolve(null)
}
