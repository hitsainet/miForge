/**
 * Read-only records the MCP server serves, mounted on the screen each belongs to (operator rule
 * 2026-11-29: every operator capability is in both the UI and the MCP server).
 */
import type { ReactNode } from 'react';
import { fetchAdapters } from '@/api/adapters';
import { fetchCheckpoints, type CheckpointListing } from '@/api/checkpoints';
import { baseOriginText } from '@/components/common/BaseOrigin';
import type { CheckpointRow } from '@/types/run';
import { fetchPack, fetchPackValidity } from '@/api/packs';
import {
  fetchApproval,
  fetchHealth,
  fetchMidataworksStatus,
  fetchPackExport,
  fetchPart,
  listApprovalActions,
  listMidataworksAvailableParts,
  listPurges,
  listRefreshModes,
} from '@/api/records';
import { RecordsPanel, type RecordSpec } from '@/components/common/Records';

/** Approvals: the actions that wait for the operator (`forge_list_approval_actions`) and one approval. */
export function ApprovalRecords(): ReactNode {
  const records: readonly RecordSpec[] = [
    { key: 'actions', label: 'Actions that wait for approval', load: () => listApprovalActions() },
    {
      key: 'approval',
      label: 'One approval',
      params: [
        {
          name: 'approval',
          label: 'Approval id',
          entry: 'id-fallback',
          reason: 'ids are on the rows above, including decided ones',
        },
      ],
      load: (p) => fetchApproval(p['approval'] ?? ''),
    },
  ];
  return <RecordsPanel title="Approval records" records={records} testId="approval-records" />;
}

/** Settings: health, refresh modes, miDataworks link and its parts, and the purge log. */
export function SystemRecords(): ReactNode {
  const records: readonly RecordSpec[] = [
    { key: 'health', label: 'Health', load: () => fetchHealth() },
    { key: 'refresh-modes', label: 'Refresh modes', load: () => listRefreshModes() },
    {
      key: 'midataworks-status',
      label: 'miDataworks status',
      load: () => fetchMidataworksStatus(),
    },
    {
      key: 'midataworks-parts',
      label: 'Parts miDataworks offers',
      load: () => listMidataworksAvailableParts(),
    },
    { key: 'purges', label: 'Purge log', load: () => listPurges() },
  ];
  return <RecordsPanel title="System records" records={records} testId="system-records" />;
}

/** Packs: one part's record (`forge_get_part`). */
export function PartRecords(): ReactNode {
  const records: readonly RecordSpec[] = [
    {
      key: 'part',
      label: 'One part',
      params: [
        {
          name: 'part',
          label: 'Part id',
          entry: 'id-fallback',
          reason: 'part ids are on the rows above, including archived ones',
        },
      ],
      load: (p) => fetchPart(p['part'] ?? ''),
    },
  ];
  return <RecordsPanel title="Part records" records={records} testId="part-records" />;
}

/** One pack version: the record, its validity and its document by value. */
export function PackRecords({
  packId,
  version,
}: {
  readonly packId: string;
  readonly version: string;
}): ReactNode {
  const records: readonly RecordSpec[] = [
    { key: 'pack', label: 'Pack version', load: () => fetchPack(packId, version) },
    { key: 'validity', label: 'Validity', load: () => fetchPackValidity(packId, version) },
    { key: 'export', label: 'Document', load: () => fetchPackExport(packId, version) },
  ];
  return (
    <RecordsPanel
      title="Pack records"
      records={records}
      testId={`pack-records-${packId}-${version}`}
    />
  );
}

/**
 * One checkpoint's source in words: a saved base names where it came from (its signal source is
 * null, since it ran no training step); every other row names its signal source.
 */
export function checkpointSourceLine(row: CheckpointRow): string {
  if (row.imported_from) return `${row.name} · Saved base · ${baseOriginText(row.imported_from)}`;
  return `${row.name} · signal source ${row.signal_source ?? 'not recorded'}`;
}

/** Checkpoints: every checkpoint (`forge_list_all_checkpoints`) and every adapter. */
export function CheckpointRecords(): ReactNode {
  const records: readonly RecordSpec[] = [
    {
      key: 'checkpoints',
      label: 'All checkpoints',
      load: () => fetchCheckpoints(),
      summarize: (value) =>
        ((value as CheckpointListing).checkpoints ?? []).map(checkpointSourceLine),
    },
    { key: 'adapters', label: 'All adapters', load: () => fetchAdapters() },
  ];
  return <RecordsPanel title="Checkpoint records" records={records} testId="checkpoint-records" />;
}
