import type { SummaryRecord } from '../types/gbench';

/**
 * Return true when an eval summary record reports a lower-is-better
 * bits-per-byte (BPB) headline metric (e.g. wikitext, paloma, long_context_ppl).
 */
export function isBpbRecord(rec: SummaryRecord): boolean {
  if (rec.higher_is_better !== false) return false;
  const metric = String(rec.metric ?? '').toLowerCase();
  if (metric.includes('bpb') || metric.includes('bits_per_byte')) return true;
  if (rec.headline_metrics && typeof rec.headline_metrics === 'object') {
    return Object.keys(rec.headline_metrics).some((k) =>
      k.toLowerCase().includes('bpb'),
    );
  }
  return false;
}

export function isWerOrCerRecord(rec: SummaryRecord): boolean {
  if (rec.higher_is_better !== false) return false;
  const metric = String(rec.metric ?? '').toLowerCase();
  return metric.includes('wer') || metric.includes('cer');
}

/**
 * Format an eval score for display:
 * - BPB (`higher_is_better === false` + bpb metric): `1.2345 bpb`
 * - WER/CER (`higher_is_better === false` + wer/cer metric): `4.25% WER` / `4.25% CER` / `4.25% er`
 * - Other lower-is-better scalar: `1.2345`
 * - Standard accuracy: `85.20%`
 */
export function formatEvalScore(rec: SummaryRecord): string {
  if (typeof rec.accuracy !== 'number' || !Number.isFinite(rec.accuracy)) {
    return '— (withheld)';
  }
  if (rec.higher_is_better === false) {
    if (isBpbRecord(rec)) {
      return `${rec.accuracy.toFixed(4)} bpb`;
    }
    if (isWerOrCerRecord(rec)) {
      const metric = String(rec.metric ?? '').toLowerCase();
      const hasWer = metric.includes('wer');
      const hasCer = metric.includes('cer');
      const suffix = hasWer && !hasCer ? 'WER' : hasCer && !hasWer ? 'CER' : 'er';
      return `${rec.accuracy.toFixed(2)}% ${suffix}`;
    }
    return rec.accuracy.toFixed(4);
  }
  return `${rec.accuracy.toFixed(2)}%`;
}

/**
 * Format a numeric delta between two runs of the same suite, matching
 * score precision (4 decimals for BPB/scalar lower-is-better, 2 for percentages).
 */
export function formatEvalDelta(delta: number, rec: SummaryRecord): string {
  const decimals =
    rec.higher_is_better === false && !isWerOrCerRecord(rec) ? 4 : 2;
  const sign = delta >= 0 ? '+' : '';
  return `${sign}${delta.toFixed(decimals)}`;
}

/**
 * Return CSS color class for a comparison delta, inverting polarity when
 * `higher_is_better === false` (negative delta = improvement = emerald).
 */
export function evalDeltaColorClass(delta: number, rec: SummaryRecord): string {
  if (delta === 0) return 'text-[var(--ink-secondary)]';
  const improved = rec.higher_is_better === false ? delta < 0 : delta > 0;
  return improved ? 'text-[var(--emerald)]' : 'text-[var(--rose)]';
}
