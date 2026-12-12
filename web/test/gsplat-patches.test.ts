import { describe, expect, it } from 'vitest'

import { depthIndexStats, installDepthIndexUpload } from '../src/depth-upload'
import { stripIdentityTransforms } from '../src/gsplat-shader'

const VERTEX_SOURCE = `void main () {
    uvec4 cen = texelFetch(u_texture, ivec2((uint(index) & 0x3ffu) << 1, uint(index) >> 10), 0);
    float selected = float((cen.w >> 24) & 0xffu);

    uint transformIndex = texelFetch(u_transformIndices, ivec2(uint(index) & 0x3ffu, uint(index) >> 10), 0).x;
    mat4 transform = mat4(
        texelFetch(u_transforms, ivec2(0, transformIndex), 0),
        texelFetch(u_transforms, ivec2(1, transformIndex), 0),
        texelFetch(u_transforms, ivec2(2, transformIndex), 0),
        texelFetch(u_transforms, ivec2(3, transformIndex), 0)
    );

    if (selected < 0.5) {
        selected = texelFetch(u_transforms, ivec2(4, transformIndex), 0).x;
    }

    mat4 viewTransform = view * transform;

    vec4 cam = viewTransform * vec4(uintBitsToFloat(cen.xyz), 1);

    uint colorTransformIndex = texelFetch(u_colorTransformIndices, ivec2(uint(index) & 0x3ffu, uint(index) >> 10), 0).x;
    mat4 colorTransform = mat4(
        texelFetch(u_colorTransforms, ivec2(0, colorTransformIndex), 0),
        texelFetch(u_colorTransforms, ivec2(1, colorTransformIndex), 0),
        texelFetch(u_colorTransforms, ivec2(2, colorTransformIndex), 0),
        texelFetch(u_colorTransforms, ivec2(3, colorTransformIndex), 0)
    );

    vec4 color = vec4((cov.w) & 0xffu, (cov.w >> 8) & 0xffu, (cov.w >> 16) & 0xffu, (cov.w >> 24) & 0xffu) / 255.0;
    vColor = colorTransform * color;

    vSelected = selected;
}
`


describe('stripIdentityTransforms', () => {
  it('removes the transform and colour-transform lookups', () => {
    const patched = stripIdentityTransforms(VERTEX_SOURCE)

    expect(patched).toContain('mat4 viewTransform = view;')
    expect(patched).toContain('vColor = color;')
    expect(patched).not.toContain('u_transformIndices')
    expect(patched).not.toContain('u_colorTransformIndices')
    expect(patched).not.toContain('colorTransform * color')
    // Everything else in the shader is preserved.
    expect(patched).toContain('vec4 cam = viewTransform * vec4(uintBitsToFloat(cen.xyz), 1);')
    expect(patched).toContain('vSelected = selected;')
  })

  it('is idempotent', () => {
    const once = stripIdentityTransforms(VERTEX_SOURCE)
    expect(stripIdentityTransforms(once)).toBe(once)
  })

  it('fails closed when gsplat changes its shader', () => {
    const unknown = 'void main () { gl_Position = vec4(0.0); }'
    expect(stripIdentityTransforms(unknown)).toBe(unknown)
  })
})

function fakeGl() {
  const calls = { bufferData: 0, bufferSubData: 0, bound: [] as unknown[] }
  const gl = {
    ARRAY_BUFFER: 0x8892,
    DYNAMIC_DRAW: 0x88e8,
    createBuffer: () => ({ id: calls.bound.length }),
    bindBuffer: (_target: number, buffer: unknown) => {
      calls.bound.push(buffer)
    },
    bufferData: () => {
      calls.bufferData++
    },
    bufferSubData: () => {
      calls.bufferSubData++
    },
  }
  return { gl: gl as unknown as WebGL2RenderingContext, calls }
}

const large = () => new Uint32Array(10_001)

describe('installDepthIndexUpload', () => {
  it('uploads a new ordering once, then only rebinds it', () => {
    const { gl, calls } = fakeGl()
    installDepthIndexUpload(gl)
    const order = large()

    gl.bufferData(gl.ARRAY_BUFFER, order, gl.DYNAMIC_DRAW)
    expect(calls.bufferData).toBe(1)
    expect(depthIndexStats(gl)).toEqual({ uploads: 1, skipped: 0 })

    // The render path sees the same array it just uploaded; no copy.
    gl.bufferData(gl.ARRAY_BUFFER, order, gl.DYNAMIC_DRAW)
    expect(calls.bufferData).toBe(1)
    expect(depthIndexStats(gl)).toEqual({ uploads: 1, skipped: 1 })
    expect(calls.bound.length).toBe(2)
  })

  it('rotates buffers so a new ordering never reuses the in-flight one', () => {
    const { gl, calls } = fakeGl()
    installDepthIndexUpload(gl)
    const first = large()
    const second = large()
    const third = large()
    const fourth = large()

    gl.bufferData(gl.ARRAY_BUFFER, first, gl.DYNAMIC_DRAW)
    gl.bufferData(gl.ARRAY_BUFFER, second, gl.DYNAMIC_DRAW)
    gl.bufferData(gl.ARRAY_BUFFER, third, gl.DYNAMIC_DRAW)
    const before = calls.bound.slice(-3)
    expect(new Set(before).size).toBe(3)

    // The fourth wraps onto the first buffer and reuses its storage.
    gl.bufferData(gl.ARRAY_BUFFER, fourth, gl.DYNAMIC_DRAW)
    expect(calls.bufferData).toBe(3)
    expect(calls.bufferSubData).toBe(1)
    expect(depthIndexStats(gl)).toEqual({ uploads: 4, skipped: 0 })
    expect(calls.bound[calls.bound.length - 1]).toBe(before[0])
  })

  it('leaves small arrays and other targets on the stock path', () => {
    const { gl, calls } = fakeGl()
    installDepthIndexUpload(gl)

    gl.bufferData(gl.ARRAY_BUFFER, new Uint32Array(4), gl.DYNAMIC_DRAW)
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(10_001), gl.DYNAMIC_DRAW)
    expect(calls.bufferData).toBe(2)
    expect(depthIndexStats(gl)).toEqual({ uploads: 0, skipped: 0 })
  })

  it('is idempotent per context', () => {
    const { gl, calls } = fakeGl()
    installDepthIndexUpload(gl)
    installDepthIndexUpload(gl)

    gl.bufferData(gl.ARRAY_BUFFER, large(), gl.DYNAMIC_DRAW)
    expect(calls.bufferData).toBe(1)
  })
})
