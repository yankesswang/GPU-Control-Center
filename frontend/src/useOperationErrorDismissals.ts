import {useSyncExternalStore} from 'react';
import {createOperationErrorDismissals, DISMISSED_ERRORS_KEY} from './operationErrorDismissals';

const store=createOperationErrorDismissals(()=>typeof window==='undefined' ? undefined : window.localStorage);
const subscribe=(listener:()=>void)=>{
  const unsubscribe=store.subscribe(listener);
  const onStorage=(event:StorageEvent)=>{if(event.key===DISMISSED_ERRORS_KEY || event.key===null) store.sync();};
  if(typeof window!=='undefined') window.addEventListener('storage',onStorage);
  store.sync();
  return ()=>{
    unsubscribe();
    if(typeof window!=='undefined') window.removeEventListener('storage',onStorage);
  };
};

export function useOperationErrorDismissals() {
  const dismissed=useSyncExternalStore(subscribe,store.getSnapshot,store.getSnapshot);
  return {isErrorDismissed:(id:string)=>dismissed.has(id),dismissError:store.dismiss};
}
