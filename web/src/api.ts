/** Typed client for the Python backend. */

export interface BuildStatus {
  state: 'queued' | 'building' | 'ready' | 'missing' | 'error'
  progress: number
  message: string
  error: string | null
  origin: string | null
  seconds: number | null
}

export interface SceneInfo {
  id: string
  name: string
  folder: string
  image: string
  ready: boolean
  splats: number
  width: number
  height: number
  status: BuildStatus
}

export interface SceneMeta {
  version: number
  key: string
  name: string
  image: string
  origin: string
  splats: number
  splat_bytes: number
  color_space: string
  width: number
  height: number
  f_px: number
  focus_m: number
  min_depth_m: number
  max_depth_m: number
  amp_scale: number
  diagonal: number
  created: number
  shot: Record<string, number>
}

export interface ShotDefaults {
  steps: number
  fps: number
  whip_frames: number
  intro_frames: number
  max_disparity: number
  whip_angle: number
  whip_ratio: number
  min_focus_depth: number
  xfade_frames: number
}

export interface Defaults {
  shot: ShotDefaults
  splat_bytes: number
  reel: {
    duration_s: number
    drift_deg: number
    whip_deg: number
    axis: 'horizontal' | 'vertical'
    loop: boolean
  }
}

export interface Health {
  ok: boolean
  version: number
  device: string | null
  scenes: number
  ready: number
  queued: number
  web_built: boolean
  uptime_s: number
}

export type ServerEvent =
  | { type: 'hello'; scenes: number; queued: number; version: number }
  | { type: 'build'; id: string; name: string; state: 'queued' | 'building' | 'ready' | 'error'; splats?: number; error?: string }
  | { type: 'scenes'; count: number }

async function getJSON<T>(url: string): Promise<T> {
  const response = await fetch(url, { headers: { accept: 'application/json' } })
  if (!response.ok) throw new Error(`${url}: ${response.status} ${response.statusText}`)
  return (await response.json()) as T
}

export const api = {
  health: () => getJSON<Health>('/api/health'),
  defaults: () => getJSON<Defaults>('/api/defaults'),
  scenes: () => getJSON<{ scenes: SceneInfo[]; queued: number }>('/api/scenes'),
  meta: (id: string) => getJSON<SceneMeta>(`/api/scenes/${id}`),
  rescan: () => fetch('/api/rescan', { method: 'POST' }).then((r) => r.json()),
}

/** Fetch a `.splat` payload, reporting byte progress when the server sends a length. */
export async function fetchSplat(
  id: string,
  onProgress?: (fraction: number, bytes: number) => void,
  signal?: AbortSignal,
): Promise<ArrayBuffer> {
  const response = await fetch(`/api/scenes/${id}/splat`, { signal })
  if (!response.ok) throw new Error(`splat ${id}: ${response.status} ${response.statusText}`)
  const total = Number(response.headers.get('content-length') ?? 0)

  if (!response.body || !total) {
    return await response.arrayBuffer()
  }

  const reader = response.body.getReader()
  const buffer = new Uint8Array(total)
  let offset = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    if (!value) continue
    buffer.set(value, offset)
    offset += value.byteLength
    onProgress?.(Math.min(1, offset / total), offset)
  }
  if (offset !== total) {
    return buffer.slice(0, offset).buffer
  }
  return buffer.buffer
}

/** Subscribe to the server's build feed; returns an unsubscribe function. */
export function subscribeEvents(
  onEvent: (event: ServerEvent) => void,
  onError?: (error: Event) => void,
): () => void {
  const source = new EventSource('/api/events')
  source.onmessage = (message) => {
    try {
      onEvent(JSON.parse(message.data) as ServerEvent)
    } catch {
      /* ignore malformed frames */
    }
  }
  if (onError) source.onerror = onError
  return () => source.close()
}
