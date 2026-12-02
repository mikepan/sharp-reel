/** Pure layout helpers for fitting one image into a viewport without cropping. */

export interface Size {
  width: number
  height: number
}

/**
 * Largest box with the source aspect that fits inside `maxWidth` x `maxHeight`.
 *
 * The reel renders every scene on its own canvas, so a crossfade never has to force
 * two differently shaped images into a single shared frame. Each stage asks this
 * helper for its own letterbox size instead.
 */
export function containSize(
  sourceWidth: number,
  sourceHeight: number,
  maxWidth: number,
  maxHeight: number,
): Size {
  const sourceAspect = Math.max(1, sourceWidth) / Math.max(1, sourceHeight)
  const maxW = Math.max(2, maxWidth)
  const maxH = Math.max(2, maxHeight)

  let width = maxW
  let height = width / sourceAspect
  if (height > maxH) {
    height = maxH
    width = height * sourceAspect
  }

  return {
    width: Math.max(2, Math.round(width)),
    height: Math.max(2, Math.round(height)),
  }
}
