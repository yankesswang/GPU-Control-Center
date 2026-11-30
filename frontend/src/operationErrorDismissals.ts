/** UI preferences only: dismissing a banner never changes a job or its history. */
export const DISMISSED_ERRORS_KEY = 'gcc:dismissed-operation-errors:v1';
type StorageAccess = () => Pick<Storage,'getItem'|'setItem'> | undefined;

export function createOperationErrorDismissals(storage:StorageAccess) {
  const listeners=new Set<()=>void>();
  const read=():string[]=>{
    try {
      const value:unknown=JSON.parse(storage()?.getItem(DISMISSED_ERRORS_KEY) || '[]');
      return Array.isArray(value) ? value.filter((id):id is string=>typeof id==='string' && id.length>0) : [];
    } catch {return [];}
  };
  let snapshot:ReadonlySet<string>=new Set(read());
  const merge=(ids:string[])=>{
    const next=new Set([...snapshot,...ids]);
    if(next.size===snapshot.size) return;
    snapshot=next;
    listeners.forEach(listener=>listener());
  };
  return {
    getSnapshot:()=>snapshot,
    subscribe:(listener:()=>void)=>{listeners.add(listener);return ()=>{listeners.delete(listener);};},
    sync:()=>merge(read()),
    dismiss:(id:string)=>{
      if(!id) return;
      merge([...read(),id]);
      try {storage()?.setItem(DISMISSED_ERRORS_KEY,JSON.stringify([...snapshot]));}
      catch {/* Keep the in-memory preference if browser storage is unavailable. */}
    },
  };
}
