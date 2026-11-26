const { contextBridge, ipcRenderer } = require('electron');
async function invokeWorkbench(action,data){
  try{return await ipcRenderer.invoke('workbench',action,data);}
  catch(error){
    const message=String(error?.message||'操作失败')
      .replace(/^Error invoking remote method ['"]workbench['"]:\s*Error:\s*/,'')
      .replace(/^Error:\s*/,'');
    const code=typeof error?.code==='string'&&/^[a-z0-9_:-]{1,128}$/i.test(error.code)
      ?error.code:'workbench_ipc_transport_failed';
    return {__workbenchIpcError:true,message:(message||'桌面操作失败').slice(0,512),code};
  }
}
contextBridge.exposeInMainWorld('workbench', Object.freeze({
  call: invokeWorkbench,
  onEvent: callback => { ipcRenderer.on('workbench-event', (_event, value) => callback(value)); }
}));
