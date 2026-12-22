// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import * as client from '../api/client';
import type { JobSummary, RunDetail, SummaryRecord } from '../types/gbench';
import { LogViewer } from './LogViewer';

vi.mock('../api/client', () => ({
  fetchRunDetail: vi.fn(),
  streamJobLogs: vi.fn(),
}));

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

const job = {
  id: 'job-1',
  run_id: 'run-1',
  mode: 'specdec',
  status: 'running',
  progress: { completed: 1, total: 4, phase: 'running specdec', unit: 'models' },
} as JobSummary;

// Shaped like the specdec_<model>.json that SpecDecBenchmarkRunner writes.
function record(model: string, over: SummaryRecord = {}): SummaryRecord {
  return {
    benchmark_type: 'specdec',
    status: 'success',
    failed: false,
    model,
    model_name: `org/${model}`,
    model_short: model,
    specdec_config: { algorithm: 'eagle3', draft_length: 3, concurrency: 1 },
    overall: { output_tok_s: 142.3, mean_acceptance_length: 2.65 },
    speedup: { output_tok_s_speedup: 1.85 },
    ...over,
  };
}

async function show(
  results: SummaryRecord[],
  models: SummaryRecord[] = [],
  failures: SummaryRecord[] = [],
) {
  vi.mocked(client.streamJobLogs).mockResolvedValue(undefined);
  vi.mocked(client.fetchRunDetail).mockResolvedValue({
    results,
    summary: { models, failures },
  } as unknown as RunDetail);
  const view = render(<LogViewer job={job} />);
  await screen.findByText(/Completed Parts/);
  return view.container;
}

const cards = () => screen.queryAllByText(/^SpecDec ·/);

describe('LogViewer SpecDec partial results', () => {
  it('shows the model, configuration and metrics of a completed result', async () => {
    const page = await show([record('m1')]);
    expect(screen.getByText('SpecDec · eagle3 · m1')).toBeTruthy();
    expect(page.textContent).toContain('draft_len=3 · concurrency=1');
    expect(screen.getByText('142.3 tok/s')).toBeTruthy();
    expect(screen.getByText('speedup 1.85x')).toBeTruthy();
    expect(screen.getByText('tau 2.65')).toBeTruthy();
    expect(screen.queryByText('failed')).toBeNull();
  });

  it('shows explicit zero as zero', async () => {
    await show([record('m1', { overall: { output_tok_s: 0 } })]);
    expect(screen.getByText('0.0 tok/s')).toBeTruthy();
  });

  it.each([undefined, null, Number.NaN, Number.POSITIVE_INFINITY])(
    'shows a dash, not a number, for %s',
    async (value) => {
      const page = await show([
        record('m1', {
          overall: { output_tok_s: value, mean_acceptance_length: value },
          speedup: null,
        }),
      ]);
      expect(screen.getByText('—')).toBeTruthy();
      expect(screen.getByText('speedup —')).toBeTruthy();
      expect(screen.getByText('tau —')).toBeTruthy();
      expect(page.textContent).not.toMatch(/NaN|Infinity|0\.0 tok/);
    },
  );

  it('shows one row per sweep point', async () => {
    const point = (draft_length: number, output_tok_s: number) => ({
      draft_length,
      concurrency: 4,
      overall: { output_tok_s },
      speedup: null,
    });
    const page = await show([record('m1', { runs: [point(3, 100), point(5, 120)] })]);
    expect(cards()).toHaveLength(1);
    expect(page.textContent).toContain('draft_len=3 · concurrency=4');
    expect(page.textContent).toContain('draft_len=5 · concurrency=4');
    expect(screen.getByText('100.0 tok/s')).toBeTruthy();
    expect(screen.getByText('120.0 tok/s')).toBeTruthy();
  });

  it('shows the error of a failed record that has no metrics or configuration', async () => {
    await show(
      [],
      [],
      [
        {
          benchmark_type: 'specdec',
          status: 'error',
          failed: true,
          model: 'm1',
          error: 'CUDA out of memory',
        },
      ],
    );
    expect(screen.getByText('SpecDec · — · m1')).toBeTruthy();
    expect(screen.getByText('failed')).toBeTruthy();
    expect(screen.getByText('CUDA out of memory')).toBeTruthy();
    expect(screen.queryByText(/tok\/s/)).toBeNull();
  });

  it.each([
    ['failed', 'No error message recorded'],
    ['skipped', 'Draft model missing'],
  ])('labels a %s record', async (status, reason) => {
    await show([
      record('m1', {
        status,
        failed: undefined,
        skip_reason: status === 'skipped' ? reason : undefined,
      }),
    ]);
    expect(screen.getByText(status)).toBeTruthy();
    expect(screen.getByText(reason)).toBeTruthy();
  });

  it('keeps the metrics when Golden verification fails', async () => {
    await show([
      record('m1', {
        status: 'failed',
        failed: undefined,
        status_reason: 'Golden Set verification failed',
      }),
    ]);
    expect(screen.getByText('failed')).toBeTruthy();
    expect(screen.getByText('Golden Set verification failed')).toBeTruthy();
    expect(screen.getByText('142.3 tok/s')).toBeTruthy();
  });

  it('separates withheld metrics from missing ones and shows the reason', async () => {
    await show([
      record('m1', {
        overall: null,
        speedup: null,
        accuracy_withheld_reason: 'incomplete warmup',
      }),
    ]);
    expect(screen.getByText('withheld')).toBeTruthy();
    expect(screen.getByText('speedup withheld')).toBeTruthy();
    expect(screen.getByText('Withheld: incomplete warmup')).toBeTruthy();
  });

  it('deduplicates identical records but not other models or configurations', async () => {
    await show([
      record('m1'),
      record('m1'),
      record('m2'),
      record('m1', {
        specdec_config: { algorithm: 'eagle3', draft_length: 5, concurrency: 1 },
      }),
    ]);
    expect(cards()).toHaveLength(3);
  });

  it('keeps records that differ in any configuration field', async () => {
    const config = (random_isl: number) => ({
      specdec_config: { algorithm: 'ngram', dataset: 'random', random_isl },
    });
    await show([record('m1', config(512)), record('m1', config(1024))]);
    expect(cards()).toHaveLength(2);
  });

  it('adds summary failures beside results without repeating a record', async () => {
    const golden = record('m1', { failed: true, error: 'golden verification errored' });
    await show(
      [golden],
      [],
      [golden, { benchmark_type: 'specdec', failed: true, model: 'm2', error: 'OOM' }],
    );
    expect(cards()).toHaveLength(2);
  });

  it('falls back to the summary when there are no result records', async () => {
    await show([], [record('m1')]);
    expect(screen.getByText('SpecDec · eagle3 · m1')).toBeTruthy();
  });
});
