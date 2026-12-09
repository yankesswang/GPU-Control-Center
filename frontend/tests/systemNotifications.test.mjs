import assert from 'node:assert/strict';
import { test } from 'node:test';
import { addMtpNotice, importantSystemJobs, markMtpNoticesRead, parseMtpNotices } from '../src/components/systemNotifications.ts';

test('MTP notices keep read status and deduplicate a repeated prerequisite on the same host', () => {
  const details = { hostId: 'a', hostName: 'Node A', prerequisite: 'model' };
  const date = '2026-12-08T00:00:00.000Z';
  const first = addMtpNotice([], details, date);
  const read = markMtpNoticesRead(first, first[0].id);
  assert.equal(read[0].read, true);
  assert.deepEqual(parseMtpNotices(JSON.stringify(read)), read);
  assert.deepEqual(parseMtpNotices('broken JSON'), []);
  const repeated = addMtpNotice(read, details, '2026-12-08T01:00:00.000Z');
  assert.equal(repeated.length, 1);
  assert.equal(repeated[0].read, false);
  assert.notEqual(repeated[0].date, first[0].date);
});

test('important system jobs prioritize uncertain execution and retain recent failures without demo or input noise', () => {
  const now = '2026-12-08T02:00:00.000Z';
  const job = { model: 'lmstudio:test', finished_at: now, created_at: now, status: 'failed', runtime_state: {} };
  const jobs = [
    { ...job, id: 'failed' },
    { ...job, id: 'unknown', status: 'unknown', finished_at: '2026-11-08T00:00:00Z' },
    { ...job, id: 'old', finished_at: '2026-11-08T00:00:00Z' },
    { ...job, id: 'demo', model: 'demo.progress' },
    { ...job, id: 'client', runtime_state: { client_error: true } },
    { ...job, id: 'mtp', runtime_state: { mtp_prerequisite: 'engine' } },
  ];
  assert.deepEqual(importantSystemJobs(jobs, Date.parse(now)).map(item => item.id), ['unknown', 'failed']);
});
