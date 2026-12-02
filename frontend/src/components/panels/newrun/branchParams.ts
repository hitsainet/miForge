/**
 * The New run screen's parameters for a branch (ENH-014 PW4, FR-PW4-5): a checkpoint's "Branch
 * from here" plan opens New run with these, and `NewRunForm` fills `model_source.resume_from`
 * and the run id from them once.
 */
export const BRANCH_PARAMS = {
  run: 'branch_of_run',
  step: 'branch_of_step',
  newRun: 'branch_run_id',
} as const;
