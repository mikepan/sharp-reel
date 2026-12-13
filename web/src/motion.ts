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
  /** Distance from the eye plane to the look-at point, in metres. */
  focus_m: number
  /** Depth of the closest content (0.1th percentile), in metres. */
  near_depth_m: number
}

export interface ShotSettings {
  axis: Axis
  duration_s: number
  /** Total arc the drift sweeps before the whip, in degrees. */
  drift_deg: number
  whip_s: number
  whip_deg: number
  whip_ratio: number
  intro_s: number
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

/**
 * The reel's default shot, and the fallback when `/api/defaults` is unreachable.
 *
 * The whip/intro still mirror `scripts/camera_config.py`; the duration and drift are
 * the viewer's own choice.
 */
export const DEFAULT_SHOT: ShotSettings = {
  axis: 'horizontal',
  duration_s: 4.0,
  drift_deg: 5,
  whip_s: 7 / 30,
  whip_deg: 10,
  whip_ratio: 20,
  intro_s: 7 / 30,
}

export const SHOT_LIMITS = {
  duration_s: [1.0, 12.0],
  drift_deg: [0.0, 20.0],
  whip_s: [0.0, 2.0],
  whip_deg: [0.0, 20.0],
  whip_ratio: [1.0, 40.0],
  intro_s: [0.0, 2.0],
} as const

/**
 * The crossfade always spans half of the whip.
 *
 * The whip is the fastest part of the move, so a fade this short still reads as a
 * dissolve while keeping the cut close to the outgoing scene's last frame.
 */
export const crossfadeSeconds = (shot: Pick<ShotSettings, 'whip_s'>): number => shot.whip_s / 2

/**
 * Maximum deflection of the pointer-driven sway, as an arc angle.
 *
 * Deliberately tiny: 0.9 deg shifts something at the near depth by about 1 % of the
 * image diagonal. Expressed as an angle so the offset scales with the scene's focus
 * distance exactly like the drift does.
 */
export const MOUSE_SWAY_DEG = 0.9

/**
 * Largest sideways travel a scene can support, as a fraction of its nearest content.
 *
 * A single-image reconstruction only has evidence for a narrow baseline: move the camera
 * further than a fraction of the nearest surface distance and disocclusion exposes
 * floaters and holes. Angular controls alone cannot express that — 16 deg is 0.14 m on a
 * 1 m-focus close-up but 40 m on a 180 m-focus landscape — so the drift and whip are
 * scaled down together when the requested arc would exceed this budget.
 */
export const MAX_TRAVEL_PER_NEAR = 0.4

/** Normalised pointer impulse, each axis in [-1, 1]. */
export interface Sway {
  x: number
  y: number
}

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

/**
 * Angular speeds for the opening lead-in, in drift-speed units.
 *
 * The whip ramps 1 -> `ratio` and then holds at `ratio` into the cut; the lead-in
 * is that ramp *reversed*, so the incoming scene enters at the speed the outgoing
 * one left and decelerates into the drift. Reversing the profile's tail instead
 * would mirror the constant-speed hold, which stops dead at the drift.
 */
export function leadInSpeeds(frames: number, ratio: number): Float64Array {
  const out = new Float64Array(Math.max(1, frames))
  const denom = Math.max(1, out.length - 1)
  for (let i = 0; i < out.length; i++) {
    const w = out.length === 1 ? 1 : i / denom
    const ease = w * w * (3 - 2 * w)
    out[i] = 1 + (ratio - 1) * (1 - ease)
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
  /** Pose at normalised progress u in [0, 1], optionally nudged by the pointer sway. */
  pose(u: number, sway?: Sway): Pose
}

/**
 * Build the arc for one scene + shot.
 *
 * The eye orbits `(0, 0, focus)` on a circle of radius `focus / cos(drift/2)`,
 * starting at `-drift/2` (horizontal) / `+drift/2` (vertical) and sweeping by
 * `drift + whip_deg`, with a mirrored whip lead-in when `intro_s > 0`. Because the
 * arm only rotates, the subject keeps its size and stays centred; what changes is
 * how much the background parallaxes behind it.
 */
export function buildTrajectory(scene: SceneConstants, shot: ShotSettings): Trajectory {
  const focus = scene.focus_m
  const driftDeg = clamp(shot.drift_deg, SHOT_LIMITS.drift_deg[0], SHOT_LIMITS.drift_deg[1])
  const whipDeg = Math.max(0, shot.whip_deg)

  // Refuse sweeps the scene cannot support: keep the widest excursion within a fraction
  // of the nearest content, shrinking the drift and the whip together.
  const nearDepth = scene.near_depth_m > 0 ? scene.near_depth_m : focus
  const budget = Math.max(1e-3, nearDepth * MAX_TRAVEL_PER_NEAR)
  const requestedHalf = (driftDeg * Math.PI) / 360
  const requestedWhip = (whipDeg * Math.PI) / 180
  const requestedTravel =
    (focus / Math.cos(requestedHalf)) * Math.sin(requestedHalf + requestedWhip)
  const travelScale = requestedTravel > budget ? budget / requestedTravel : 1
  const halfDrift = requestedHalf * travelScale
  const whipRad = requestedWhip * travelScale

  // Half the drift angle is the arm's tilt, so the lateral offset is focus * tan(half).
  const amplitude = focus * Math.tan(halfDrift)
  const radius = Math.hypot(focus, amplitude)
  const total = 2 * halfDrift + whipRad
  const vertical = shot.axis === 'vertical'

  const duration = clamp(shot.duration_s, SHOT_LIMITS.duration_s[0], SHOT_LIMITS.duration_s[1])
  const frames = Math.max(4, Math.round(duration * FPS_REF))
  let introFrames = Math.round(clamp(shot.intro_s, 0, SHOT_LIMITS.intro_s[1]) * FPS_REF)
  introFrames = Math.max(0, Math.min(introFrames, frames - 2))
  const rest = Math.max(2, frames - introFrames)
  const whipFrames = Math.max(1, Math.round(clamp(shot.whip_s, 0, SHOT_LIMITS.whip_s[1]) * FPS_REF))

  const ratio = Math.max(1, shot.whip_ratio)
  const profile = speedProfile(rest, whipFrames, ratio)
  let sweep = cumulative(profile)
  const last = sweep[sweep.length - 1] || 1
  // Angular scale that turns a speed in drift units into an angle for this sweep.
  const angularScale = total / last
  for (let i = 0; i < sweep.length; i++) sweep[i] = (sweep[i] / last) * total

  if (introFrames > 0) {
    // Mirror of the whip ramp, at the same angular scale, so the junction meets the
    // drift at exactly the drift speed instead of dropping from the whip speed.
    const intro = cumulative(leadInSpeeds(introFrames, ratio))
    const end = intro[intro.length - 1] || 1
    for (let i = 0; i < intro.length; i++) intro[i] = (intro[i] - end) * angularScale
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
    pose(u: number, sway?: Sway): Pose {
      const progress = clamp(u, 0, 1) * (framesTotal - 1)
      const lower = Math.floor(progress)
      const frac = progress - lower
      const theta = thetaAtIndex(lower) * (1 - frac) + thetaAtIndex(lower + 1) * frac
      let eye = eyeAt(theta)

      if (sway && (sway.x !== 0 || sway.y !== 0)) {
        // Slide the eye along the camera's right/down axes while still looking at the
        // focus point, so the subject stays put and the background parallaxes.
        const basis = cameraFromEye(eye, focus).basis
        const gain = focus * Math.tan((MOUSE_SWAY_DEG * Math.PI) / 360)
        const x = (sway.x > 1 ? 1 : sway.x < -1 ? -1 : sway.x) * gain
        const y = (sway.y > 1 ? 1 : sway.y < -1 ? -1 : sway.y) * gain
        eye = [
          eye[0] + basis[0][0] * x + basis[0][1] * y,
          eye[1] + basis[1][0] * x + basis[1][1] * y,
          eye[2] + basis[2][0] * x + basis[2][1] * y,
        ]
      }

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

/** The bits of a scene's metadata the pinhole maths needs. */
export interface PinholeSource {
  f_px: number
  height: number
}

/** Pinhole intrinsics for a canvas of `width x height` showing a scene of `sourceHeight`. */
export function intrinsicsForCanvas(scene: PinholeSource, width: number, height: number) {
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
