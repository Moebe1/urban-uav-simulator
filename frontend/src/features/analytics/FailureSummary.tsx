/** Censored runs are reported separately because they are absent from the histogram bars. */
export function FailureSummary({ noun, count }: { noun: string; count: number }) {
  return <p className="failure-summary">
    <strong>{count} {noun} failure{count === 1 ? '' : 's'}</strong>
    <span>censored runs, not shown in the bars</span>
  </p>
}
