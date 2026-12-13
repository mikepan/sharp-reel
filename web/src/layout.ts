/** Pure layout helpers for mapping a scene image onto the viewer surface. */

/**
 * Uniform source-pixel -> viewer-pixel scale that makes the source cover the viewer.
 *
 * The viewer is the whole window, so there is no letterbox: a source whose aspect
 * differs from the window is scaled up until it covers both axes and the overflow is
 * cropped. The crop comes from the projection's focal length alone (the principal
 * point stays centred), so the cropped-away part of the source is never rasterised:
 * the drawing buffer is exactly the pixels the window can show.
 *
 * Both axes share one scale, so the image is never stretched.
 */
export function coverScale(
  sourceWidth: number,
  sourceHeight: number,
  viewerWidth: number,
  viewerHeight: number,
): number {
  const sourceW = Math.max(1, sourceWidth)
  const sourceH = Math.max(1, sourceHeight)
  const viewerW = Math.max(1, viewerWidth)
  const viewerH = Math.max(1, viewerHeight)
  return Math.max(viewerW / sourceW, viewerH / sourceH)
}
