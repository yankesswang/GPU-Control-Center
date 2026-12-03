import assert from 'node:assert/strict';
import {test} from 'node:test';
import {API_ERROR_ZH, localizeApiError} from '../src/apiErrorText.ts';

class FakeApiError extends Error {
  constructor(message, code) { super(message); this.code = code; }
}

test('zh-TW uses the code table', () => {
  const err = new FakeApiError('Incorrect host operation password.', 'host_password_invalid');
  assert.equal(localizeApiError(err, 'fallback', 'zh-TW'), API_ERROR_ZH.host_password_invalid);
});

test('en shows the English backend detail for coded errors', () => {
  const err = new FakeApiError('Incorrect host operation password.', 'host_password_invalid');
  assert.equal(localizeApiError(err, 'fallback', 'en'), 'Incorrect host operation password.');
});

test('unknown codes fall back to the message, legacy Chinese strings still translate', () => {
  assert.equal(localizeApiError(new FakeApiError('Job not found', 'not_found'), 'x', 'zh-TW'), 'Job not found');
  assert.equal(localizeApiError(new Error('連線逾時'), 'x', 'en'), 'Connection timed out');
});

test('non-errors use the caller fallback', () => {
  assert.equal(localizeApiError('boom', 'Action failed', 'en'), 'Action failed');
});
