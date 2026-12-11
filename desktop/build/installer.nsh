; Custom NSIS hooks for Blackbox Analyze installers & uninstallers.
; Fixes Windows MAX_PATH (260-char) and cross-drive Rename failures during
; overwrite installs when electron-builder's default un.atomicRMDir moves
; previous files into $PLUGINSDIR on C:.

!macro _bbaSafeCleanDir DIR
  Push $0
  Push $1
  StrCpy $0 "${DIR}"
  ${If} $0 != ""
    StrCpy $1 $0 1 -1
    ${If} $1 == "\"
      StrCpy $0 $0 -1
    ${EndIf}
    StrLen $1 $0
    ${If} $1 > 3
      ${If} ${FileExists} "$0\*.*"
        nsExec::Exec '"$SYSDIR\cmd.exe" /C if exist "$0" rmdir /s /q "\\?\$0"'
        Pop $1
        RMDir /r "$0"
      ${EndIf}
    ${EndIf}
  ${EndIf}
  Pop $1
  Pop $0
!macroend

!macro customCheckAppRunning
  Push $0
  Push $1
  Push $2
  Push $3
  Push $4

  ; Stop the application and any child processes (dsh-cli node.exe, python, etc.)
  ; before uninstalling or overwriting files.
  nsExec::Exec '"$SYSDIR\cmd.exe" /C taskkill /F /T /IM "${APP_EXECUTABLE_FILENAME}" >nul 2>&1'
  Pop $0
  Sleep 600

!ifndef BUILD_UNINSTALLER
  ; Inspect any previous installation registered under this AppId and clean long-path
  ; resources (and cross-drive directories) before uninstallOldVersion runs Rename.
  ReadRegStr $1 SHELL_CONTEXT "${INSTALL_REGISTRY_KEY}" InstallLocation
  ${If} $1 == ""
    ReadRegStr $1 HKEY_CURRENT_USER "${INSTALL_REGISTRY_KEY}" InstallLocation
  ${EndIf}

  ${If} $1 != ""
    StrCpy $2 $1 1 -1
    ${If} $2 == "\"
      StrCpy $1 $1 -1
    ${EndIf}
    StrLen $2 $1
    ${If} $2 > 3
      ${If} ${FileExists} "$1\resources\*.*"
      ${OrIf} ${FileExists} "$1\${APP_EXECUTABLE_FILENAME}"
      ${OrIf} ${FileExists} "$1\${UNINSTALL_FILENAME}"
        ${If} ${FileExists} "$1\resources\*.*"
          nsExec::Exec '"$SYSDIR\cmd.exe" /C if exist "$1\resources" rmdir /s /q "\\?\$1\resources"'
          Pop $0
        ${EndIf}

        ; $PLUGINSDIR lives on C:; default un.atomicRMDir uses Rename across volumes,
        ; which always fails on D:/E:/etc. Clean cross-drive installs directly.
        StrCpy $3 $1 2
        StrCpy $4 $TEMP 2
        ${If} $3 != $4
          !insertmacro _bbaSafeCleanDir "$1"
          DeleteRegKey SHELL_CONTEXT "${UNINSTALL_REGISTRY_KEY}"
          !ifdef UNINSTALL_REGISTRY_KEY_2
            DeleteRegKey SHELL_CONTEXT "${UNINSTALL_REGISTRY_KEY_2}"
          !endif
          DeleteRegKey SHELL_CONTEXT "${INSTALL_REGISTRY_KEY}"
          ${If} $installMode == "all"
            DeleteRegKey HKEY_CURRENT_USER "${UNINSTALL_REGISTRY_KEY}"
            !ifdef UNINSTALL_REGISTRY_KEY_2
              DeleteRegKey HKEY_CURRENT_USER "${UNINSTALL_REGISTRY_KEY_2}"
            !endif
            DeleteRegKey HKEY_CURRENT_USER "${INSTALL_REGISTRY_KEY}"
          ${EndIf}
        ${EndIf}
      ${EndIf}
    ${EndIf}
  ${EndIf}

  ; Also pre-clean target $INSTDIR\resources in case of an unregistered overwrite.
  StrCpy $1 $INSTDIR
  StrCpy $2 $1 1 -1
  ${If} $2 == "\"
    StrCpy $1 $1 -1
  ${EndIf}
  StrLen $2 $1
  ${If} $2 > 3
  ${AndIf} ${FileExists} "$1\resources\*.*"
    nsExec::Exec '"$SYSDIR\cmd.exe" /C if exist "$1\resources" rmdir /s /q "\\?\$1\resources"'
    Pop $0
  ${EndIf}
!endif

  ClearErrors
  Pop $4
  Pop $3
  Pop $2
  Pop $1
  Pop $0
!macroend

!macro customRemoveFiles
  Push $0
  Push $1
  SetOutPath $TEMP
  !insertmacro _bbaSafeCleanDir "$INSTDIR"
  ClearErrors
  Pop $1
  Pop $0
!macroend

!ifndef BUILD_UNINSTALLER
!macro _bbaHandleOldUninstallFallback
  ${If} $R0 != 0
    Push $1
    Push $2
    ReadRegStr $1 SHELL_CONTEXT "${INSTALL_REGISTRY_KEY}" InstallLocation
    ${If} $1 == ""
      ReadRegStr $1 HKEY_CURRENT_USER "${INSTALL_REGISTRY_KEY}" InstallLocation
    ${EndIf}
    ${If} $1 != ""
      StrCpy $2 $1 1 -1
      ${If} $2 == "\"
        StrCpy $1 $1 -1
      ${EndIf}
      StrLen $2 $1
      ${If} $2 > 3
        ${If} ${FileExists} "$1\resources\*.*"
        ${OrIf} ${FileExists} "$1\${APP_EXECUTABLE_FILENAME}"
        ${OrIf} ${FileExists} "$1\${UNINSTALL_FILENAME}"
          !insertmacro _bbaSafeCleanDir "$1"
        ${EndIf}
      ${EndIf}
    ${EndIf}
    Pop $2
    Pop $1
    ClearErrors
  ${EndIf}
!macroend

!macro customUnInstallCheck
  !insertmacro _bbaHandleOldUninstallFallback
!macroend

!macro customUnInstallCheckCurrentUser
  !insertmacro _bbaHandleOldUninstallFallback
!macroend
!endif
