/**
 * WSP's read-only records, each the twin of an MCP read: providers, held-out uses, candidates
 * (list, one, its run document and verdict) and a program; and, on a run's screen, its ledger and
 * record document.
 */
import type { ReactNode } from 'react';
import {
  fetchWspCandidate,
  fetchWspCandidateRunDocument,
  fetchWspCandidateVerdict,
  fetchWspLedger,
  fetchWspProgram,
  fetchWspRecord,
  listWspCandidates,
  listWspHeldoutUses,
  listWspProviders,
} from '@/api/wsp';
import { RecordsPanel, type RecordParam, type RecordSpec } from '@/components/common/Records';

const CANDIDATE: RecordParam = {
  name: 'candidate',
  label: 'Candidate id (wspc_…)',
  entry: 'id-fallback',
  reason: 'candidate ids are listed by "Candidates" above',
};

export function WspRecords(): ReactNode {
  const records: readonly RecordSpec[] = [
    { key: 'providers', label: 'Providers', load: () => listWspProviders() },
    { key: 'heldout-uses', label: 'Held-out uses', load: () => listWspHeldoutUses() },
    { key: 'candidates', label: 'Candidates', load: () => listWspCandidates() },
    {
      key: 'candidate',
      label: 'One candidate',
      params: [CANDIDATE],
      load: (p) => fetchWspCandidate(p['candidate'] ?? ''),
    },
    {
      key: 'candidate-run-document',
      label: "A candidate's run document",
      params: [CANDIDATE],
      load: (p) => fetchWspCandidateRunDocument(p['candidate'] ?? ''),
    },
    {
      key: 'candidate-verdict',
      label: "A candidate's verdict",
      params: [CANDIDATE],
      load: (p) => fetchWspCandidateVerdict(p['candidate'] ?? ''),
    },
    {
      key: 'program',
      label: 'One program',
      params: [
        {
          name: 'program',
          label: 'Program digest',
          entry: 'id-fallback',
          reason: "a program's digest is on its run's screen",
        },
      ],
      load: (p) => fetchWspProgram(p['program'] ?? ''),
    },
  ];
  return <RecordsPanel title="WSP records" records={records} testId="wsp-records" />;
}

export function WspRunRecords({ runId }: { readonly runId: string }): ReactNode {
  const records: readonly RecordSpec[] = [
    { key: 'ledger', label: 'Ledger', load: () => fetchWspLedger(runId) },
    { key: 'record', label: 'Record document', load: () => fetchWspRecord(runId) },
  ];
  return <RecordsPanel title="Run records" records={records} testId="wsp-run-records" />;
}
