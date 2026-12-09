import assert from 'node:assert/strict';
import {test} from 'node:test';
import {assessNodeDisk, formatDiskSize, volumeDiskLevel} from '../src/components/diskStatus.ts';

const GIB = 1024 ** 3;

const makeNode = (metrics) => ({
  id: 'n1', name: 'Rig', mode: 'host', default_runtime: 'lmstudio',
  status: 'online', maintenance: false, last_seen: new Date().toISOString(),
  capabilities: [], metrics,
});

test('volumeDiskLevel classifies ok, warning, and critical by percent or free space', () => {
  assert.equal(volumeDiskLevel(60, 100 * GIB), 'ok');
  assert.equal(volumeDiskLevel(86, 50 * GIB), 'warning');
  assert.equal(volumeDiskLevel(70, 15 * GIB), 'warning');
  assert.equal(volumeDiskLevel(93, 50 * GIB), 'critical');
  assert.equal(volumeDiskLevel(70, 8 * GIB), 'critical');
});

test('assessNodeDisk flags critical inode or secondary volume even if system disk percent is ok', () => {
  const inodeNode = makeNode({disk_percent: 40, disk_free_bytes: 200 * GIB, disk_inode_percent: 96});
  assert.equal(assessNodeDisk(inodeNode).level, 'critical');

  const secNode = makeNode({
    disk_percent: 50,
    disk_free_bytes: 200 * GIB,
    disk_volumes: [
      {mount: '/', total_bytes: 400 * GIB, used_bytes: 200 * GIB, free_bytes: 200 * GIB, percent: 50, is_system: true},
      {mount: '/mnt/models', total_bytes: 1000 * GIB, used_bytes: 950 * GIB, free_bytes: 50 * GIB, percent: 95, is_system: false},
    ],
  });
  const assessment = assessNodeDisk(secNode);
  assert.equal(assessment.level, 'critical');
  assert.equal(assessment.secondaryAlertVolume?.mount, '/mnt/models');
});

test('formatDiskSize formats bytes cleanly', () => {
  assert.equal(formatDiskSize(null), '—');
  assert.equal(formatDiskSize(9.1 * GIB), '9.1 GiB');
  assert.equal(formatDiskSize(1.5 * 1024 ** 4), '1.50 TiB');
});
