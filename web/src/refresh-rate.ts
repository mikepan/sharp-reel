/**
 * Half-refresh target from rAF cadence.
 *
 * The reel renders every other `requestAnimationFrame`, so its target frame
 * time is twice the measured display interval: 16.7 ms on a 120 Hz panel,
 * 33.3 ms on a 60 Hz panel. Deltas from stalls are ignored; the median keeps a
 * single hitch from doubling (or halving) the estimate.
 */
export function halfRefreshTarget(deltas: number[]): number {
  const valid = deltas.filter((delta) => delta > 0 && delta < 100).sort((a, b) => a - b)
  if (valid.length === 0) return 1000 / 60
  const median = valid[Math.floor(valid.length / 2)]
  return Math.max(1000 / 240, Math.min(1000 / 20, median * 2))
}
