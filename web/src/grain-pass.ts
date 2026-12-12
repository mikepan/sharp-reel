/**
 * In-canvas film grain.
 *
 * The scene is rendered into an offscreen colour texture, then a single full-screen
 * pass samples that texture and the noise tile and applies the same `overlay` mix the
 * CSS grain layer used to do in the compositor. Keeping the grain in the canvas removes
 * a second full-screen compositing layer (and its `mix-blend-mode` blend) at the cost
 * of one extra full-screen fragment pass.
 *
 * Texture units 5 and 6 are used deliberately: gsplat owns units 0-4 and does not
 * rebind them between frames, so sampling from a free unit cannot disturb the splat
 * textures.
 */

import { createNoiseTile, NOISE_SIZE, type GrainSettings } from './grain'

const VERTEX = `#version 300 es
precision highp float;
out vec2 v_uv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  v_uv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
`

const FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D u_scene;
uniform sampler2D u_noise;
uniform float u_intensity;
uniform vec2 u_tile;
uniform float u_frame;
in vec2 v_uv;
out vec4 fragColor;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

void main() {
  vec4 scene = texture(u_scene, v_uv);
  if (u_intensity <= 0.0 || scene.a <= 0.0) {
    fragColor = scene;
    return;
  }
  // The canvas is premultiplied, so unpremultiply before the overlay and put the
  // alpha back afterwards. Fully opaque pixels take the same path as the CSS layer.
  vec3 base = clamp(scene.rgb / scene.a, 0.0, 1.0);
  vec2 shift = vec2(hash(vec2(u_frame, 1.0)), hash(vec2(u_frame, 7.0)));
  float grain = texture(u_noise, v_uv * u_tile + shift).r;
  vec3 low = 2.0 * base * grain;
  vec3 high = 1.0 - 2.0 * (1.0 - base) * (1.0 - grain);
  vec3 over = mix(low, high, step(vec3(0.5), base));
  fragColor = vec4(mix(base, over, u_intensity) * scene.a, scene.a);
}
`

function compile(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type)
  if (!shader) throw new Error('cannot create shader')
  gl.shaderSource(shader, source)
  gl.compileShader(shader)
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader)
    gl.deleteShader(shader)
    throw new Error(`grain shader: ${log ?? 'unknown error'}`)
  }
  return shader
}

function link(gl: WebGL2RenderingContext): WebGLProgram {
  const vertex = compile(gl, gl.VERTEX_SHADER, VERTEX)
  const fragment = compile(gl, gl.FRAGMENT_SHADER, FRAGMENT)
  const program = gl.createProgram()
  if (!program) throw new Error('cannot create program')
  gl.attachShader(program, vertex)
  gl.attachShader(program, fragment)
  gl.linkProgram(program)
  gl.deleteShader(vertex)
  gl.deleteShader(fragment)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program)
    gl.deleteProgram(program)
    throw new Error(`grain program: ${log ?? 'unknown error'}`)
  }
  return program
}

export class GrainPass {
  private readonly gl: WebGL2RenderingContext
  private program: WebGLProgram | null = null
  private sceneTexture: WebGLTexture | null = null
  private noiseTexture: WebGLTexture | null = null
  private framebuffer: WebGLFramebuffer | null = null
  private width = 0
  private height = 0
  private failed = false
  private uScene: WebGLUniformLocation | null = null
  private uNoise: WebGLUniformLocation | null = null
  private uIntensity: WebGLUniformLocation | null = null
  private uTile: WebGLUniformLocation | null = null
  private uFrame: WebGLUniformLocation | null = null

  constructor(gl: WebGL2RenderingContext) {
    this.gl = gl
  }

  /**
   * Allocate or resize the offscreen target. Returns false when the GPU path is
   * unavailable, in which case the caller should render straight to the canvas.
   */
  resize(width: number, height: number): boolean {
    if (this.failed) return false
    if (width <= 0 || height <= 0) return false
    if (!this.ensure()) return false
    if (width === this.width && height === this.height) return true

    const gl = this.gl
    const active = gl.getParameter(gl.ACTIVE_TEXTURE) as number
    // Never bind our RGBA8 target on a unit gsplat owns (0-4): its draw expects
    // the integer splat textures there.
    gl.activeTexture(gl.TEXTURE5)
    gl.bindTexture(gl.TEXTURE_2D, this.sceneTexture)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null)
    gl.activeTexture(active)
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.framebuffer)
    gl.framebufferTexture2D(
      gl.FRAMEBUFFER,
      gl.COLOR_ATTACHMENT0,
      gl.TEXTURE_2D,
      this.sceneTexture,
      0,
    )
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER)
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      this.fail('offscreen framebuffer incomplete')
      return false
    }
    this.width = width
    this.height = height
    return true
  }

  /** Bind the offscreen target for the scene draw. */
  bindScene(): boolean {
    if (!this.sceneTexture || !this.framebuffer) return false
    this.gl.bindFramebuffer(this.gl.FRAMEBUFFER, this.framebuffer)
    return true
  }

  /** Composite the offscreen scene and grain into the default framebuffer. */
  compose(settings: GrainSettings, cssWidth: number, cssHeight: number, now: number): void {
    const gl = this.gl
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    if (!this.program || !this.sceneTexture || !this.noiseTexture) return
    const active = gl.getParameter(gl.ACTIVE_TEXTURE) as number

    // Cover the whole default framebuffer even if the offscreen target is mid-resize.
    gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight)
    gl.disable(gl.DEPTH_TEST)
    gl.disable(gl.BLEND)
    gl.useProgram(this.program)

    // gsplat owns units 0-4; 5 and 6 are free and leave its bindings untouched.
    gl.activeTexture(gl.TEXTURE5)
    gl.bindTexture(gl.TEXTURE_2D, this.sceneTexture)
    gl.uniform1i(this.uScene, 5)
    gl.activeTexture(gl.TEXTURE6)
    gl.bindTexture(gl.TEXTURE_2D, this.noiseTexture)
    gl.uniform1i(this.uNoise, 6)

    const span = NOISE_SIZE * Math.max(0.01, settings.size)
    gl.uniform1f(this.uIntensity, settings.intensity)
    gl.uniform2f(this.uTile, cssWidth / span, cssHeight / span)
    gl.uniform1f(this.uFrame, Math.floor(now / (1000 / 30)))
    gl.drawArrays(gl.TRIANGLES, 0, 3)
    gl.activeTexture(active)
  }

  dispose(): void {
    const gl = this.gl
    try {
      if (this.framebuffer) gl.deleteFramebuffer(this.framebuffer)
      if (this.sceneTexture) gl.deleteTexture(this.sceneTexture)
      if (this.noiseTexture) gl.deleteTexture(this.noiseTexture)
      if (this.program) gl.deleteProgram(this.program)
    } catch {
      /* context already gone */
    }
    this.framebuffer = null
    this.sceneTexture = null
    this.noiseTexture = null
    this.program = null
    this.width = 0
    this.height = 0
  }

  private ensure(): boolean {
    if (this.program) return true
    const gl = this.gl
    try {
      const program = link(gl)
      const sceneTexture = gl.createTexture()
      const noiseTexture = gl.createTexture()
      const framebuffer = gl.createFramebuffer()
      if (!sceneTexture || !noiseTexture || !framebuffer) throw new Error('cannot allocate grain target')
      const active = gl.getParameter(gl.ACTIVE_TEXTURE) as number

      gl.activeTexture(gl.TEXTURE5)
      gl.bindTexture(gl.TEXTURE_2D, sceneTexture)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)

      gl.activeTexture(gl.TEXTURE6)
      gl.bindTexture(gl.TEXTURE_2D, noiseTexture)
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.R8,
        NOISE_SIZE,
        NOISE_SIZE,
        0,
        gl.RED,
        gl.UNSIGNED_BYTE,
        createNoiseTile(),
      )
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
      gl.activeTexture(active)

      this.program = program
      this.sceneTexture = sceneTexture
      this.noiseTexture = noiseTexture
      this.framebuffer = framebuffer
      this.uScene = gl.getUniformLocation(program, 'u_scene')
      this.uNoise = gl.getUniformLocation(program, 'u_noise')
      this.uIntensity = gl.getUniformLocation(program, 'u_intensity')
      this.uTile = gl.getUniformLocation(program, 'u_tile')
      this.uFrame = gl.getUniformLocation(program, 'u_frame')
      return true
    } catch (error) {
      this.fail(String(error))
      return false
    }
  }

  private fail(reason: string): void {
    if (this.failed) return
    this.failed = true
    console.warn(`[sharp] in-canvas grain unavailable (${reason}); drawing without grain`)
  }
}
