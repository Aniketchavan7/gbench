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

import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { useState } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import * as client from '../api/client';
import type { JobSpec, JobSummary } from '../types/gbench';
import { createDefaultJobSpec } from '../utils/cliPreview';
import { SubmitView } from './SubmitView';

vi.mock('../api/client', () => ({
  ApiError: class extends Error {},
  createJob: vi.fn(),
  dryRunJob: vi.fn(),
  preflightJob: vi.fn(),
}));

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

const noop = () => {};

function Harness({ initial }: { initial: JobSpec }) {
  const [spec, setSpec] = useState(initial);
  return (
    <SubmitView
      spec={spec}
      onChange={setSpec}
      catalog={null}
      capabilities={null}
      hardwareData={null}
      onEnqueued={noop}
    />
  );
}

// The form labels are not bound with htmlFor, so find the control next to the label.
function control(flag: string): HTMLInputElement | null {
  const label = screen.queryByText(flag, { selector: 'label' });
  return label?.parentElement?.parentElement?.querySelector('input, select') ?? null;
}

describe('SubmitView SpecDec', () => {
  it('shows the backend defaults after switching to SpecDec mode', () => {
    render(<Harness initial={createDefaultJobSpec('performance')} />);
    expect(control('--draft-length')).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: /SpecDec & MTP/i }));

    expect(control('--specdec-algorithm')?.value).toBe('');
    expect(control('--draft-length')?.value).toBe('3');
    expect(control('--specdec-dataset')?.value).toBe('mtbench');
    expect(control('--specdec-concurrency')?.value).toBe('1');
    expect(control('--specdec-max-output-tokens')?.value).toBe('1024');
    expect(control('--specdec-warmup')?.value).toBe('2');
  });

  it('keeps edits across renders and submits them as a SpecDec job', () => {
    vi.mocked(client.createJob).mockResolvedValue({ id: 'job-1' } as JobSummary);
    render(<Harness initial={createDefaultJobSpec('specdec')} />);

    fireEvent.change(control('--specdec-algorithm')!, { target: { value: 'ngram' } });
    fireEvent.change(control('--draft-length')!, { target: { value: '4 5' } });
    fireEvent.change(control('--specdec-warmup')!, { target: { value: '0' } });
    expect(control('--draft-length')?.value).toBe('4 5');

    fireEvent.click(screen.getByRole('button', { name: /Enqueue Job/i }));

    expect(client.createJob).toHaveBeenCalledTimes(1);
    expect(vi.mocked(client.createJob).mock.calls[0][0]).toMatchObject({
      mode: 'specdec',
      specdec_algorithm: 'ngram',
      draft_length: [4, 5],
      specdec_warmup: 0,
      quality_only: false,
    });
  });

  it('removes local-only settings for a remote endpoint', () => {
    vi.mocked(client.createJob).mockResolvedValue({ id: 'job-1' } as JobSummary);
    render(<Harness initial={createDefaultJobSpec('specdec')} />);

    expect(control('--num-gpus *')).not.toBeNull();
    fireEvent.click(screen.getByRole('button', { name: /Remote Endpoint/i }));
    expect(control('--num-gpus *')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: /Enqueue Job/i }));

    expect(vi.mocked(client.createJob).mock.calls[0][0]).toMatchObject({
      remote_endpoint: 'http://127.0.0.1:8000/v1',
      num_gpus: null,
    });
  });

  it('warns when the algorithm needs a draft model', () => {
    render(
      <Harness
        initial={{ ...createDefaultJobSpec('specdec'), specdec_algorithm: 'eagle3' }}
      />,
    );
    expect(screen.getByText(/--draft-model is required/)).toBeTruthy();
  });
});
