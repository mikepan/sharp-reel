import { describe, expect, it } from 'vitest'

import fixture from './fixtures/motion.json'
import {
  buildTrajectory,
  FPS_REF,
  intrinsicsForCanvas,
  projectPoint,
  type Axis,
  type PinholeSource,
  type SceneConstants,
  type ShotSettings,
} from '../src/motion'

interface FixtureSample {
  u: number
  eye: [number, number, number]
  view: number[]
  theta_deg: number
}

interface FixtureCase {
  name: string
  axis: Axis
  shot: Omit<ShotSettings, 'axis'>
  frames: number
  samples: FixtureSample[]
}

const scene = fixture.scene as unknown as SceneConstants & PinholeSource
const cases = fixture.cases as unknown as FixtureCase[]

const maxAbsDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let worst = 0
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]))
  return worst
}

describe('orbit path parity with scripts/orbit_path.py', () => {
  for (const testCase of cases) {
    const shot: ShotSettings = { ...testCase.shot, axis: testCase.axis }
    const trajectory = buildTrajectory(scene, shot)

    it(`${testCase.name}: frame count`, () => {
      expect(trajectory.frames).toBe(testCase.frames)
    })

    it(`${testCase.name}: eyes match Python to <1e-5 m`, () => {
      let worst = 0
      for (const sample of testCase.samples) {
        const pose = trajectory.pose(sample.u)
        worst = Math.max(worst, maxAbsDiff(pose.eye, sample.eye))
      }
      expect(worst).toBeLessThan(1e-5)
    })

    it(`${testCase.name}: extrinsics match Python to <1e-5`, () => {
      let worst = 0
      for (const sample of testCase.samples) {
        const pose = trajectory.pose(sample.u)
        worst = Math.max(worst, maxAbsDiff(pose.view, sample.view))
      }
      expect(worst).toBeLessThan(1e-5)
    })
  }
})

describe('gsplat.js camera consumes our pose unchanged', () => {
  it('view matrix equals the Python extrinsics', async () => {
    const { Camera, Quaternion, Vector3 } = await import('gsplat')
    const testCase = cases[0]
    const trajectory = buildTrajectory(scene, { ...testCase.shot, axis: testCase.axis })

    let worst = 0
    for (const sample of testCase.samples) {
      const pose = trajectory.pose(sample.u)
      const camera = new Camera()
      camera.data.setSize(1920, 1080)
      camera.data.fx = 2000
      camera.data.fy = 2000
      camera.position = new Vector3(...pose.eye)
      camera.rotation = new Quaternion(...pose.quaternion)
      camera.update()

      // gsplat stores the matrix column-major; compare transposed to our row-major.
      const buffer = camera.data.viewMatrix.buffer as number[]
      const asRows = buffer.map((_, index) => buffer[(index % 4) * 4 + Math.floor(index / 4)])
      worst = Math.max(worst, maxAbsDiff(asRows, sample.view))
    }
    expect(worst).toBeLessThan(1e-5)
  })

  it('projects world points to the same pixels', async () => {
    const { Camera, Quaternion, Vector3 } = await import('gsplat')
    const width = 1920
    const height = 1282
    const intrinsics = intrinsicsForCanvas(scene, width, height)
    const trajectory = buildTrajectory(scene, { ...DEFAULT, axis: 'horizontal' })

    const points: Array<[number, number, number]> = [
      [0, 0, scene.focus_m],
      [0.4, -0.2, scene.focus_m + 0.5],
      [-0.3, 0.15, scene.focus_m - 0.4],
    ]

    let worst = 0
    for (const u of [0, 0.25, 0.5, 0.75, 1]) {
      const pose = trajectory.pose(u)
      const camera = new Camera()
      camera.data.setSize(width, height)
      camera.data.fx = intrinsics.fx
      camera.data.fy = intrinsics.fy
      camera.position = new Vector3(...pose.eye)
      camera.rotation = new Quaternion(...pose.quaternion)
      camera.update()

      const projection = camera.data.projectionMatrix.buffer as number[]
      const view = camera.data.viewMatrix.buffer as number[]

      for (const point of points) {
        const ours = projectPoint(point, pose.view, intrinsics)

        // clip = projection * view * (point, 1)
        const v = [
          view[0] * point[0] + view[4] * point[1] + view[8] * point[2] + view[12],
          view[1] * point[0] + view[5] * point[1] + view[9] * point[2] + view[13],
          view[2] * point[0] + view[6] * point[1] + view[10] * point[2] + view[14],
          view[3] * point[0] + view[7] * point[1] + view[11] * point[2] + view[15],
        ]
        const c = [
          projection[0] * v[0] + projection[4] * v[1] + projection[8] * v[2] + projection[12] * v[3],
          projection[1] * v[0] + projection[5] * v[1] + projection[9] * v[2] + projection[13] * v[3],
          projection[2] * v[0] + projection[6] * v[1] + projection[10] * v[2] + projection[14] * v[3],
          projection[3] * v[0] + projection[7] * v[1] + projection[11] * v[2] + projection[15] * v[3],
        ]
        const theirs = {
          x: ((c[0] / c[3] + 1) * width) / 2,
          y: ((1 - c[1] / c[3]) * height) / 2,
        }
        worst = Math.max(worst, Math.abs(ours.x - theirs.x), Math.abs(ours.y - theirs.y))
      }
    }
    expect(worst).toBeLessThan(1e-3)
  })
})

describe('pointer sway', () => {
  const trajectory = buildTrajectory(scene, DEFAULT)
  const intrinsics = intrinsicsForCanvas(scene, 1200, 802)

  it('moves the eye but keeps the focus point dead centre', () => {
    const target: [number, number, number] = [0, 0, scene.focus_m]
    const plain = trajectory.pose(0.5)

    for (const sway of [
      { x: 1, y: 0 },
      { x: 0, y: 1 },
      { x: -0.6, y: -0.8 },
    ]) {
      const pose = trajectory.pose(0.5, sway)
      const moved = Math.hypot(
        pose.eye[0] - plain.eye[0],
        pose.eye[1] - plain.eye[1],
        pose.eye[2] - plain.eye[2],
      )
      expect(moved).toBeGreaterThan(0)

      const projected = projectPoint(target, pose.view, intrinsics)
      expect(Math.abs(projected.x - 600)).toBeLessThan(0.5)
      expect(Math.abs(projected.y - 401)).toBeLessThan(0.5)
    }
  })

  it('stays subtle: the nearest content shifts a couple of percent at most', () => {
    const near: [number, number, number] = [0, 0, scene.focus_m * 0.6]
    const atRest = projectPoint(near, trajectory.pose(0.5).view, intrinsics)
    const deflected = projectPoint(near, trajectory.pose(0.5, { x: 1, y: 0 }).view, intrinsics)
    const shift = Math.hypot(atRest.x - deflected.x, atRest.y - deflected.y)

    expect(shift).toBeGreaterThan(2)
    expect(shift).toBeLessThan(25)
  })

  it('does nothing at rest', () => {
    const plain = trajectory.pose(0.4)
    const zero = trajectory.pose(0.4, { x: 0, y: 0 })
    expect(zero.eye).toEqual(plain.eye)
  })
})

describe('travel budget', () => {
  it('leaves close-ups alone', () => {
    const closeUp = { focus_m: 1.0, near_depth_m: 0.619 }
    const shot: ShotSettings = { ...DEFAULT, drift_deg: 6, whip_deg: 10 }
    // 16 deg of sweep at 1 m is 0.23 m of travel, inside 40 % of the 0.62 m near depth.
    expect(buildTrajectory(closeUp, shot).total_deg).toBeCloseTo(16, 1)
  })

  it('shrinks the sweep on a far-focus scene', () => {
    const landscape = { focus_m: 179.6, near_depth_m: 13.9 }
    const shot: ShotSettings = { ...DEFAULT, drift_deg: 6, whip_deg: 10 }
    const trajectory = buildTrajectory(landscape, shot)
    // 16 deg there would be ~40 m of travel against a 5.6 m budget.
    expect(trajectory.total_deg).toBeLessThan(3)
    expect(trajectory.total_deg).toBeGreaterThan(1)
    expect(trajectory.amplitude_m).toBeLessThan(13.9 * 0.4 + 0.01)
  })
})

describe('lead-in', () => {
  /** Per-frame angular steps of the whole clip, in degrees. */
  const stepsFor = (shot: ShotSettings): number[] => {
    const trajectory = buildTrajectory(scene, shot)
    const steps: number[] = []
    for (let i = 1; i < trajectory.frames; i++) {
      const previous = trajectory.pose((i - 1) / (trajectory.frames - 1)).theta_deg
      const current = trajectory.pose(i / (trajectory.frames - 1)).theta_deg
      steps.push(Math.abs(current - previous))
    }
    return steps
  }

  it('decelerates into the drift instead of stopping dead', () => {
    const introFrames = Math.round(DEFAULT.intro_s * FPS_REF)
    expect(introFrames).toBeGreaterThan(1)
    const steps = stepsFor(DEFAULT)

    // The lead-in is the whip ramp reversed: it starts at the whip speed...
    expect(steps[0] / steps[introFrames]).toBeGreaterThan(10)
    // ...slows down every frame...
    for (let i = 1; i < introFrames; i++) {
      expect(steps[i]).toBeLessThanOrEqual(steps[i - 1] + 1e-9)
    }
    // ...and meets the drift at the drift's own speed: no velocity step at the cut.
    const junction = steps[introFrames] / steps[introFrames - 1]
    expect(junction).toBeGreaterThan(0.9)
    expect(junction).toBeLessThan(1.1)
  })

  it('keeps the whip side accelerating smoothly', () => {
    const steps = stepsFor(DEFAULT)
    // Acceleration is continuous; no single frame multiplies the speed by more than
    // the smoothstep's own steepest step (measured 2.3x at the start of the ramp).
    for (let i = 1; i < steps.length; i++) {
      expect(steps[i] / Math.max(steps[i - 1], 1e-9)).toBeLessThan(2.5)
    }
  })
})

const DEFAULT: ShotSettings = {
  axis: 'horizontal',
  duration_s: 3,
  drift_deg: 6,
  whip_s: 7 / 30,
  whip_deg: 10,
  whip_ratio: 20,
  intro_s: 7 / 30,
}
