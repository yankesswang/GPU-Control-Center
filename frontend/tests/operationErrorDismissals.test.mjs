import assert from 'node:assert/strict';
import {test} from 'node:test';
import {createOperationErrorDismissals,DISMISSED_ERRORS_KEY} from '../src/operationErrorDismissals.ts';

function storage() {
  const values=new Map();
  return {getItem:key=>values.get(key) ?? null,setItem:(key,value)=>values.set(key,value)};
}

test('closed errors stay closed after navigation, host switching and a fresh page load',()=>{
  const browser=storage();
  const first=createOperationErrorDismissals(()=>browser);
  first.dismiss('failed-job-1');
  const remounted=createOperationErrorDismissals(()=>browser);
  assert.equal(remounted.getSnapshot().has('failed-job-1'),true);
  assert.equal(remounted.getSnapshot().has('new-failed-job-2'),false);
  first.dismiss('failed-job-other-host');
  assert.equal(first.getSnapshot().has('failed-job-1'),true);
});

test('all mounted views are notified and cross-tab dismissals merge',()=>{
  const browser=storage();
  const first=createOperationErrorDismissals(()=>browser);
  const second=createOperationErrorDismissals(()=>browser);
  let updates=0;
  const unsubscribe=first.subscribe(()=>updates++);
  first.dismiss('old-job');
  first.dismiss('old-job');
  assert.equal(updates,1);
  second.dismiss('new-job');
  first.sync();
  assert.deepEqual([...first.getSnapshot()].sort(),['new-job','old-job']);
  assert.equal(updates,2);
  unsubscribe();
  first.dismiss('third-job');
  assert.equal(updates,2);
});

test('blocked storage and malformed data do not restore a dismissed error in this session',()=>{
  const blocked=createOperationErrorDismissals(()=>{throw Error('Storage disabled');});
  blocked.dismiss('failed-job');
  blocked.sync();
  assert.equal(blocked.getSnapshot().has('failed-job'),true);
  const browser=storage();
  browser.setItem(DISMISSED_ERRORS_KEY,'{broken');
  const first=createOperationErrorDismissals(()=>browser);
  assert.equal(first.getSnapshot().size,0);
  first.dismiss('valid-job');
  assert.equal(createOperationErrorDismissals(()=>browser).getSnapshot().has('valid-job'),true);
});
