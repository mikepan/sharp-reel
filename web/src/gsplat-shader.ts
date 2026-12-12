/**
 * Pure shader-source rewrites applied to gsplat.js before its programs compile.
 *
 * SHARP's `.splat` payloads have exactly one splat set with an identity object
 * transform and no colour transforms. gsplat's vertex shader still fetches the
 * transform/colour-transform textures and builds two `mat4`s **per vertex** for
 * every one of the 1.18 M splats. Those fetches and multiplies are identity
 * operations, so dropping them is bit-identical to the stock shader while
 * removing 10 of its 11 texture fetches.
 *
 * The rewriter is deliberately string based and fails closed: if gsplat changes
 * its shader layout, the caller keeps the stock source instead of risking a
 * visual change. It is exported so the rewrite itself can be unit tested.
 */

const VERTEX_TRANSFORM = /    uint transformIndex = texelFetch\(u_transformIndices[\s\S]*?    mat4 viewTransform = view \* transform;/

const VERTEX_COLOR_TRANSFORM = /    uint colorTransformIndex = texelFetch\(u_colorTransformIndices[\s\S]*?    vColor = colorTransform \* color;/


/**
 * Replace the per-vertex transform and colour-transform lookups with the
 * identity operations they perform for a SHARP splat.
 *
 * Returns `source` unchanged when the expected blocks are not present.
 */
export function stripIdentityTransforms(source: string): string {
  if (!VERTEX_TRANSFORM.test(source) || !VERTEX_COLOR_TRANSFORM.test(source)) {
    return source
  }

  return source
    .replace(VERTEX_TRANSFORM, '    mat4 viewTransform = view;')
    .replace(
      VERTEX_COLOR_TRANSFORM,
      `    vec4 color = vec4((cov.w) & 0xffu, (cov.w >> 8) & 0xffu, (cov.w >> 16) & 0xffu, (cov.w >> 24) & 0xffu) / 255.0;
    vColor = color;`,
    )
}
