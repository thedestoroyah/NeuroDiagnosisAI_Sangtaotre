#!/bin/bash
# render.sh <in.docx> <out.pdf>: chuyển docx sang pdf bằng x2t của OnlyOffice
F=/home/thedestoroyah/.local/share/onlyoffice/desktopeditors/data/fonts
P=$(mktemp --suffix=.xml)
cat > $P <<X
<?xml version="1.0" encoding="utf-8"?>
<TaskQueueDataConvert xmlns:xsd="http://www.w3.org/2001/XMLSchema" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<m_sFileFrom>$1</m_sFileFrom><m_sFileTo>$2</m_sFileTo><m_nFormatTo>513</m_nFormatTo>
<m_sAllFontsPath>$F/AllFonts.js</m_sAllFontsPath><m_sFontDir>/usr/share/fonts</m_sFontDir><m_bIsNoBase64>true</m_bIsNoBase64>
</TaskQueueDataConvert>
X
rm -f "$2"; (cd /opt/onlyoffice/desktopeditors/converter && timeout 120 ./x2t $P >/dev/null 2>&1); rm -f $P; test -s "$2"
