/**
 * Runtime patches over gsplat.js 1.2.9.
 *
 * They live in the app rather than in `node_modules` so a clean `npm install`
 * cannot silently drop them. Both are scoped to gsplat internals this viewer
 * relies on and both fail closed (keep stock behaviour) if the internals move.
 */

import { RenderProgram } from 'gsplat'

import { stripIdentityTransforms } from './gsplat-shader'

type ShaderSourceMethods = {
  _getVertexSource: () => string
  _getFragmentSource: () => string
  __sharpShaderPatched?: { vertex: boolean; fragment: boolean }
}

let programsPatched = false

/**
 * Compile gsplat's render program with the identity-transform vertex shader.
 *
 * The fragment shader is left untouched: its outline branch always resolves to
 * the plain gaussian path for this viewer, but keeping it makes the rewrite
 * provably bit-identical on the pixel side. Must run before the first render.
 */
export function patchGsplatPrograms(): void {
  if (programsPatched) return
  programsPatched = true

  const prototype = RenderProgram.prototype as unknown as ShaderSourceMethods
  if (
    typeof prototype._getVertexSource !== 'function' ||
    typeof prototype._getFragmentSource !== 'function'
  ) {
    console.warn('[sharp] gsplat shader hooks not found; keeping stock shaders')
    return
  }

  const vertex = stripIdentityTransforms(prototype._getVertexSource.call(prototype))
  if (vertex === prototype._getVertexSource.call(prototype)) {
    console.warn('[sharp] gsplat vertex shader changed; keeping stock transforms')
    return
  }
  prototype._getVertexSource = () => vertex
  prototype.__sharpShaderPatched = { vertex: true, fragment: false }
}

/** Diagnose the shader patch from the console (or an e2e probe). */
export function shaderPatchStatus(): { vertex: boolean; fragment: boolean } | null {
  const prototype = RenderProgram.prototype as unknown as ShaderSourceMethods
  return prototype.__sharpShaderPatched ?? null
}
