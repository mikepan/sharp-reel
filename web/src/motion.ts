/**
 * Camera path for the reel — a direct port of `scripts/orbit_path.py` plus the
 * look-at construction from `sharp.utils.camera.create_camera_matrix`.
 *
 * The Python renderer works on a fixed frame count (`num_steps`). Here the same
 * curve is evaluated continuously, so changing the duration or the display
 * refresh rate alters the speed, never the shape:
 *
 *   - the speed profile is still built on a 30 fps reference grid (so the
 *     defaults reproduce the rendered clips sample for sample),
 *   - the cumulative angle is normalised to the same total sweep,
 *   - `pose(u)` interpolates between grid points.
 */

export type Axis = 'horizontal' | 'vertical'

export interface SceneConstants {
  focus_m: number
  amp_scale: number
  f_px: number
  width: number
  height: number
}

export interface ShotSettings {
  axis: Axis
  duration_s: number
  whip_s: number
  whip_deg: number
  whip_ratio: number
  intro_s: number
  max_disparity: number
}

export type Vec3 = [number, number, number]

export interface Pose {
  /** Eye position in metres, OpenCV world axes. */
  eye: Vec3
  /** Camera-to-world rotation as (x, y, z, w), matching gsplat.js' Quaternion. */
  quaternion: [number, number, number, number]
  /** World-to-camera matrix, row-major (same numbers as the Python extrinsics). */
  view: number[]
  /** Arc angle in degrees, for HUD/plots. */
  theta_deg: number
}

export const FPS_REF = 30

/** Mirrors `scripts/camera_config.py` defaults (3 s clip, 7-frame whip/intro). */
export const DEFAULT_SHOT: ShotSettings = {
  axis: 'horizontal',
  duration_s: 3.0,
  whip_s: 7 / 30,
  whip_deg: 22,
  whip_ratio: 20,
  intro_s: 7 / 30,
  max_disparity: 0.075,
}

export const SHOT_LIMITS = {
  duration_s: [1.0, 12.0],
  whip_s: [0.0, 2.0],
  whip_deg: [0.0, 60.0],
  whip_ratio: [1.0, 40.0],
  intro_s: [0.0, 1.5],
  max_disparity: [0.01, 0.2],
} as const

const clamp = (value: number, min: number, max: number) =>
  value < min ? min : value > max ? max : value

/** Angular speed per reference frame: 1.0 early, smoothstep up to `ratio` at the tail. */
export function speedProfile(n: number, rampFrames: number, ratio: number): Float64Array {
  const count = Math.max(1, n)
  const ramp = Math.max(1, rampFrames)
  const span = Math.max(1, count - 1)
  const t0 = 1 - (2 * ramp) / span
  const t1 = 1 - ramp / span
  const out = new Float64Array(count)
  for (let i = 0; i < count; i++) {
    const u = count === 1 ? 0 : i / (count - 1)
    const w = clamp((u - t0) / Math.max(1e-9, t1 - t0), 0, 1)
    const ease = w * w * (3 - 2 * w)
    out[i] = 1 + (ratio - 1) * ease
  }
  return out
}

function cumulative(values: Float64Array): Float64Array {
  const out = new Float64Array(values.length)
  let sum = 0
  for (let i = 0; i < values.length; i++) {
    sum += values[i]
    out[i] = sum
  }
  return out
}

export interface Trajectory {
  readonly frames: number
  readonly amplitude_m: number
  readonly radius_m: number
  readonly drift_deg: number
  readonly total_deg: number
  /** Pose at normalised progress u in [0, 1]. */
  pose(u: number): Pose
}

/**
 * Build the arc for one scene + shot.
 *
 * The eye orbits `(0, 0, focus)` on a circle of radius `hypot(focus, amplitude)`,
 * starting at `-half_drift` (horizontal) / `+half_drift` (vertical) and sweeping
 * by `drift + whip_deg`, with a mirrored whip lead-in when `intro_s > 0`.
 */
export function buildTrajectory(scene: SceneConstants, shot: ShotSettings): Trajectory {
  const focus = scene.focus_m
  const amplitude = Math.max(0, shot.max_disparity) * scene.amp_scale
  const radius = Math.hypot(focus, amplitude)
  const halfDrift = Math.atan2(amplitude, focus)
  const total = 2 * halfDrift + (Math.max(0, shot.whip_deg) * Math.PI) / 180
  const vertical = shot.axis === 'vertical'

  const duration = clamp(shot.duration_s, SHOT_LIMITS.duration_s[0], SHOT_LIMITS.duration_s[1])
  const frames = Math.max(4, Math.round(duration * FPS_REF))
  let introFrames = Math.round(clamp(shot.intro_s, 0, SHOT_LIMITS.intro_s[1]) * FPS_REF)
  introFrames = Math.max(0, Math.min(introFrames, frames - 2))
  const rest = Math.max(2, frames - introFrames)
  const whipFrames = Math.max(1, Math.round(clamp(shot.whip_s, 0, SHOT_LIMITS.whip_s[1]) * FPS_REF))

  const profile = speedProfile(rest, whipFrames, Math.max(1, shot.whip_ratio))
  let sweep = cumulative(profile)
  const last = sweep[sweep.length - 1] || 1
  for (let i = 0; i < sweep.length; i++) sweep[i] = (sweep[i] / last) * total

  if (introFrames > 0) {
    // Mirror of the whip, reversed and decelerating into the drift.
    const tail = new Float64Array(introFrames)
    for (let i = 0; i < introFrames; i++) tail[i] = profile[profile.length - 1 - i]
    const introSpan = sweep[rest - 1] - sweep[Math.max(0, rest - 1 - introFrames)]
    const intro = cumulative(tail)
    const end = intro[intro.length - 1] || 1
    for (let i = 0; i < intro.length; i++) intro[i] = (intro[i] / end) * introSpan - introSpan
    const merged = new Float64Array(intro.length + sweep.length)
    merged.set(intro, 0)
    merged.set(sweep, intro.length)
    sweep = merged
  }

  const framesTotal = sweep.length
  const thetaAtIndex = (index: number): number => {
    const sweepValue = sweep[Math.max(0, Math.min(index, sweep.length - 1))]
    return vertical ? halfDrift - sweepValue : -halfDrift + sweepValue
  }

  const eyeAt = (theta: number): Vec3 =>
    vertical
      ? [0, radius * Math.sin(theta), focus - radius * Math.cos(theta)]
      : [radius * Math.sin(theta), 0, focus - radius * Math.cos(theta)]

  return {
    frames: framesTotal,
    amplitude_m: amplitude,
    radius_m: radius,
    drift_deg: (2 * halfDrift * 180) / Math.PI,
    total_deg: (total * 180) / Math.PI,
    pose(u: number): Pose {
      const progress = clamp(u, 0, 1) * (framesTotal - 1)
      const lower = Math.floor(progress)
      const frac = progress - lower
      const theta = thetaAtIndex(lower) * (1 - frac) + thetaAtIndex(lower + 1) * frac
      const eye = eyeAt(theta)
      const { quaternion, view } = cameraFromEye(eye, focus)
      return {
        eye,
        quaternion,
        view,
        theta_deg: (theta * 180) / Math.PI,
      }
    },
  }
}

/** Port of `create_camera_matrix(eye, (0,0,focus), (0,-1,0), inverse=True)`. */
export function cameraFromEye(
  eye: Vec3,
  focus: number,
): { quaternion: [number, number, number, number]; view: number[]; basis: number[][] } {
  const target: Vec3 = [0, 0, focus]
  const up: Vec3 = [0, -1, 0]

  let front: Vec3 = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]
  front = normalize(front)
  const right = normalize(cross(front, up))
  const down = cross(front, right)

  // Columns are the camera axes: camera-to-world, matching `torch.stack(..., dim=-1)`.
  const rotation = [
    [right[0], down[0], front[0]],
    [right[1], down[1], front[1]],
    [right[2], down[2], front[2]],
  ]

  // Extrinsics: [R^T | -R^T t].
  const view = [
    rotation[0][0], rotation[1][0], rotation[2][0], -(eye[0] * rotation[0][0] + eye[1] * rotation[1][0] + eye[2] * rotation[2][0]),
    rotation[0][1], rotation[1][1], rotation[2][1], -(eye[0] * rotation[0][1] + eye[1] * rotation[1][1] + eye[2] * rotation[2][1]),
    rotation[0][2], rotation[1][2], rotation[2][2], -(eye[0] * rotation[0][2] + eye[1] * rotation[1][2] + eye[2] * rotation[2][2]),
    0, 0, 0, 1,
  ]

  return { quaternion: quaternionFromRotation(rotation), view, basis: rotation }
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

function normalize(v: Vec3): Vec3 {
  const length = Math.hypot(v[0], v[1], v[2]) || 1
  return [v[0] / length, v[1] / length, v[2] / length]
}

/** Shepperd conversion, same branch structure as `sharp.utils.linalg`. */
export function quaternionFromRotation(m: number[][]): [number, number, number, number] {
  const [[m00, m01, m02], [m10, m11, m12], [m20, m21, m22]] = m
  const trace = m00 + m11 + m22
  let w: number, x: number, y: number, z: number

  if (trace > 0) {
    const s = Math.sqrt(Math.max(1 + trace, 1e-12)) * 2
    w = 0.25 * s
    x = (m21 - m12) / s
    y = (m02 - m20) / s
    z = (m10 - m01) / s
  } else if (m00 >= m11 && m00 >= m22) {
    const s = Math.sqrt(Math.max(1 + m00 - m11 - m22, 1e-12)) * 2
    w = (m21 - m12) / s
    x = 0.25 * s
    y = (m01 + m10) / s
    z = (m02 + m20) / s
  } else if (m11 >= m22) {
    const s = Math.sqrt(Math.max(1 - m00 + m11 - m22, 1e-12)) * 2
    w = (m02 - m20) / s
    x = (m01 + m10) / s
    y = 0.25 * s
    z = (m12 + m21) / s
  } else {
    const s = Math.sqrt(Math.max(1 - m00 - m11 + m22, 1e-12)) * 2
    w = (m10 - m01) / s
    x = (m02 + m20) / s
    y = (m12 + m21) / s
    z = 0.25 * s
  }

  const norm = Math.hypot(x, y, z, w) || 1
  return [x / norm, y / norm, z / norm, w / norm]
}

/** Pinhole intrinsics for a canvas of `width x height` showing a scene of `sourceHeight`. */
export function intrinsicsForCanvas(scene: SceneConstants, width: number, height: number) {
  const scale = height / scene.height
  return {
    fx: scene.f_px * scale,
    fy: scene.f_px * scale,
    cx: width / 2,
    cy: height / 2,
  }
}

/** Project a world point through a row-major view matrix and pinhole intrinsics. */
export function projectPoint(
  point: Vec3,
  view: number[],
  intrinsics: { fx: number; fy: number; cx: number; cy: number },
): { x: number; y: number; depth: number } {
  const [px, py, pz] = point
  const cx = view[0] * px + view[1] * py + view[2] * pz + view[3]
  const cy = view[4] * px + view[5] * py + view[6] * pz + view[7]
  const cz = view[8] * px + view[9] * py + view[10] * pz + view[11]
  return {
    x: (intrinsics.fx * cx) / cz + intrinsics.cx,
    y: (intrinsics.fy * cy) / cz + intrinsics.cy,
    depth: cz,
  }
}
