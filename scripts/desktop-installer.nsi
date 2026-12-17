; Build with scripts/build_desktop.ps1 so install and removal use the same file list.
Unicode true
RequestExecutionLevel user
SetCompressor /FINAL zlib
SetDatablockOptimize off
ManifestSupportedOS all
!include "MUI2.nsh"
!include "FileFunc.nsh"
!include "x64.nsh"
!include "WinVer.nsh"

!define PRODUCT "AutoML Studio 4"
!define ARP "Software\Microsoft\Windows\CurrentVersion\Uninstall\AutoMLStudio4"
!define WEBVIEW "SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
Name "${PRODUCT}"
OutFile "${OUTPUT}"
InstallDir "$LOCALAPPDATA\Programs\${PRODUCT}"
VIProductVersion "4.0.0.5"
VIAddVersionKey /LANG=1042 "ProductName" "${PRODUCT}"
VIAddVersionKey /LANG=1042 "ProductVersion" "${VERSION}"
VIAddVersionKey /LANG=1042 "FileVersion" "${VERSION}"
VIAddVersionKey /LANG=1042 "FileDescription" "AutoML Studio 설치 프로그램"
VIAddVersionKey /LANG=1042 "LegalCopyright" "AutoML Studio contributors"
!define MUI_ICON "${APP_ICON}"
!define MUI_UNICON "${APP_ICON}"
!define MUI_ABORTWARNING
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\AutoML-Studio.exe"
!define MUI_FINISHPAGE_RUN_TEXT "AutoML Studio 열기"
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "Korean"

Var qa
Function .onInit
    ${IfNot} ${IsNativeAMD64}
    ${OrIfNot} ${AtLeastWin10}
        MessageBox MB_ICONSTOP|MB_OK "Windows 10 또는 11의 x64 버전에서 실행하세요." /SD IDOK
        Abort
    ${EndIf}
    ; EdgeUpdate stores its machine entry in the 32-bit registry view.
    ReadRegStr $0 HKLM "${WEBVIEW}" "pv"
    ${If} $0 == ""
        ReadRegStr $0 HKCU "${WEBVIEW}" "pv"
    ${EndIf}
    ${If} $0 == ""
    ${OrIf} $0 == "0.0.0.0"
        MessageBox MB_ICONEXCLAMATION|MB_OK "실행하려면 Microsoft Edge WebView2 런타임이 필요합니다. Microsoft 사이트에서 설치해 주세요." /SD IDOK
    ${EndIf}
    ${GetParameters} $0
    ClearErrors
    ${GetOptions} $0 "/QA" $1
    ${IfNot} ${Errors}
        StrCpy $qa 1
    ${EndIf}
FunctionEnd

!macro RequireClosed
    ${If} ${FileExists} "$INSTDIR\AutoML-Studio.exe"
        System::Call 'kernel32::CreateFileW(w "$INSTDIR\AutoML-Studio.exe", i 0x40000000, i 0, p 0, i 3, i 0x80, p 0) p.r0'
        ${If} $0 == -1
            MessageBox MB_ICONSTOP|MB_OK "시스템 트레이에서 AutoML Studio를 종료한 뒤 다시 시도하세요." /SD IDOK
            Abort
        ${EndIf}
        System::Call 'kernel32::CloseHandle(p r0)'
    ${EndIf}
!macroend

Section "AutoML Studio"
    SetShellVarContext current
    SetRegView 64
    ReadRegStr $0 HKCU "${ARP}" "InstallLocation"
    ${If} $0 != $INSTDIR
    ${OrIf} $qa == 1
        ; Only a registered installation can be updated in place.
        FindFirst $1 $2 "$INSTDIR\*"
        ${While} $2 != ""
            ${If} $2 != "."
            ${AndIf} $2 != ".."
                FindClose $1
                MessageBox MB_ICONSTOP|MB_OK "선택한 위치에 다른 파일이 있습니다. 빈 폴더를 선택하세요." /SD IDOK
                Abort
            ${EndIf}
            FindNext $1 $2
        ${EndWhile}
        FindClose $1
    ${Else}
        ; Never run an unverified old uninstaller or recursively remove user files.
        ReadRegStr $1 HKCU "${ARP}" "PayloadLayout"
        ${If} $1 != "${PAYLOAD}"
            MessageBox MB_ICONSTOP|MB_OK "이전 실행 파일과 섞이지 않도록 기존 AutoML Studio를 먼저 제거하거나 비어 있는 다른 폴더를 선택하세요. 프로젝트는 설치 폴더와 별도로 보관됩니다." /SD IDOK
            Abort
        ${EndIf}
    ${EndIf}
    !insertmacro RequireClosed
    !include "${BUILD}\install-files.nsh"
    SetOutPath "$INSTDIR"
    WriteUninstaller "$INSTDIR\Uninstall.exe"
    ${If} $qa != 1
        CreateShortcut "$DESKTOP\${PRODUCT}.lnk" "$INSTDIR\AutoML-Studio.exe"
        CreateShortcut "$SMPROGRAMS\${PRODUCT}.lnk" "$INSTDIR\AutoML-Studio.exe"
        WriteRegStr HKCU "${ARP}" "PayloadLayout" "${PAYLOAD}"
        WriteRegStr HKCU "${ARP}" "DisplayName" "${PRODUCT}"
        WriteRegStr HKCU "${ARP}" "DisplayVersion" "${VERSION}"
        WriteRegStr HKCU "${ARP}" "InstallLocation" "$INSTDIR"
        WriteRegStr HKCU "${ARP}" "DisplayIcon" "$INSTDIR\AutoML-Studio.exe"
        WriteRegStr HKCU "${ARP}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
        WriteRegDWORD HKCU "${ARP}" "EstimatedSize" ${SIZE_KB}
        WriteRegDWORD HKCU "${ARP}" "NoModify" 1
        WriteRegDWORD HKCU "${ARP}" "NoRepair" 1
    ${EndIf}
SectionEnd

Section "Uninstall"
    SetShellVarContext current
    SetRegView 64
    !insertmacro RequireClosed
    ReadRegStr $0 HKCU "${ARP}" "InstallLocation"
    ${If} $0 == $INSTDIR
        Delete "$DESKTOP\${PRODUCT}.lnk"
        Delete "$SMPROGRAMS\${PRODUCT}.lnk"
        DeleteRegKey HKCU "${ARP}"
    ${EndIf}
    !include "${BUILD}\remove-files.nsh"
    Delete "$INSTDIR\Uninstall.exe"
    RMDir "$INSTDIR"
SectionEnd
