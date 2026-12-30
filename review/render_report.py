"""Render the editable Markdown report to an embedded-font Chinese PDF."""
from pathlib import Path
from io import BytesIO
from html import escape
import json
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether

ROOT=Path(__file__).resolve().parents[1]

def main():
    fonts=Path('C:/Windows/Fonts')
    pdfmetrics.registerFont(TTFont('Song',str(fonts/'simsun.ttc'),subfontIndex=0))
    pdfmetrics.registerFont(TTFont('Hei',str(fonts/'simhei.ttf')))
    pdfmetrics.registerFontFamily('Song',normal='Song',bold='Hei',italic='Song',boldItalic='Hei')
    out=ROOT/'output/pdf'
    out.mkdir(parents=True,exist_ok=True)
    output=out/'课程大作业报告_第8组.pdf'
    width=A4[0]-88
    base=ParagraphStyle('Body',fontName='Song',fontSize=10.3,leading=17.2,spaceAfter=7,wordWrap='CJK',allowWidows=0,allowOrphans=0)
    styles={1:ParagraphStyle('Title',parent=base,fontName='Hei',fontSize=20,leading=28,spaceAfter=18),
            2:ParagraphStyle('Section',parent=base,fontName='Hei',fontSize=13.5,leading=20,spaceBefore=12,spaceAfter=8,keepWithNext=True),
            3:ParagraphStyle('Subsection',parent=base,fontName='Hei',fontSize=11.5,leading=18,spaceBefore=8,spaceAfter=6,keepWithNext=True)}
    table_style=ParagraphStyle('Cell',parent=base,fontSize=8.2,leading=12.5,spaceAfter=0)
    caption=ParagraphStyle('Caption',parent=base,fontSize=8.5,leading=13,textColor=colors.HexColor('#4b5563'),spaceAfter=10)
    def markup(text):
        text=text.replace('−','-').replace('–','-').replace('—','-')
        text=escape(text)
        text=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',text)
        text=re.sub(r'`([^`]+)`',r'\1',text)
        text=re.sub(r'https?://[^\s<>，。；）]+',lambda m: '<link href="'+m[0]+'" color="#17637b">'+m[0]+'</link>',text)
        return text
    def equation(text):
        text=text.replace(r'\mathcal L',r'\mathcal{L}').rstrip('.')
        buffer=BytesIO()
        fig=plt.figure(figsize=(8,.7))
        fig.text(.5,.5,'$'+text+'$',ha='center',va='center',fontsize=15)
        fig.savefig(buffer,format='png',dpi=200,bbox_inches='tight',pad_inches=.10,facecolor='white')
        plt.close(fig)
        buffer.seek(0)
        image=Image(buffer)
        image.drawWidth=image.imageWidth/200*72
        image.drawHeight=image.imageHeight/200*72
        factor=min(1.,width/image.drawWidth)
        image.drawWidth*=factor
        image.drawHeight*=factor
        image.hAlign='CENTER'
        return image
    lines=(ROOT/'FINAL_REPORT.md').read_text(encoding='utf-8').splitlines()
    story=[]
    index=0
    while index<len(lines):
        line=lines[index].strip()
        if not line:
            index+=1
            continue
        heading=re.match(r'^(#{1,3}) (.*)',line)
        if heading:
            text=markup(heading[2])
            if len(heading[1])==1 and '：' in text:
                title,subtitle=text.split('：',1)
                text=title+'<br/><font size="13">'+subtitle+'</font>'
            story.append(Paragraph(text,styles[len(heading[1])]))
            index+=1
            continue
        if line.startswith('\\['):
            story.extend([equation(line[2:-2]),Spacer(1,8)])
            index+=1
            continue
        image=re.match(r'!\[(.*?)\]\((.*?)\)',line)
        if image:
            image_path=ROOT/image[2]
            img=Image(str(image_path))
            ratio=min(width/img.imageWidth,210/img.imageHeight)
            img.drawWidth=img.imageWidth*ratio
            img.drawHeight=img.imageHeight*ratio
            img.hAlign='CENTER'
            story.extend([Spacer(1,6),img,Spacer(1,5)])
            index+=1
            continue
        if line.startswith('|'):
            rows=[]
            while index<len(lines) and lines[index].strip().startswith('|'):
                cells=[v.strip() for v in lines[index].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?',cell) for cell in cells):
                    rows.append(cells)
                index+=1
            count=len(rows[0])
            if 'ΔHR' in ''.join(rows[0]):
                widths=[width*.17,width*.11,width*.36,width*.36]
            elif count==5:
                widths=[width*.20,width*.25,width*.17,width*.17,width*.21]
            elif count==4 and rows[0][0]=='范围':
                widths=[width*.26,width*.34,width*.20,width*.20]
            elif count==4:
                widths=[width*.14,width*.46,width*.20,width*.20]
            elif count==3:
                widths=[width*.60,width*.20,width*.20]
            else:
                widths=[width*.27,width*.73]
            cells=[[Paragraph(markup(c),table_style) for c in row] for row in rows]
            table=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([
                ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e6eff2')),
                ('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#237d92')),
                ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f5f7f8')]),
                ('VALIGN',(0,0),(-1,-1),'TOP'),
                ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
                ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),
                ('LINEBELOW',(0,-1),(-1,-1),.4,colors.HexColor('#9ca3af'))]))
            story.extend([KeepTogether([table]) if len(rows)<=5 else table,Spacer(1,10)])
            continue
        paragraph=[line]
        while index+1<len(lines) and lines[index+1].strip() and not re.match(r'^(#|\||!\[|\\\[)',lines[index+1].strip()):
            index+=1
            paragraph.append(lines[index].strip())
        text=' '.join(paragraph)
        story.append(Paragraph(markup(text),caption if text.startswith('图 ') else base))
        index+=1
    def footer(canvas,doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor('#d1d5db'))
        canvas.line(44,36,A4[0]-44,36)
        canvas.setFont('Song',8)
        canvas.setFillColor(colors.HexColor('#64748b'))
        canvas.drawString(44,23,'机器学习理论课大作业 | 第8组 | 杨雯迪、陈诺瑶')
        canvas.drawRightString(A4[0]-44,23,str(doc.page))
        canvas.restoreState()
    doc=SimpleDocTemplate(str(output),pagesize=A4,rightMargin=44,leftMargin=44,topMargin=42,bottomMargin=49,
        title='基于 ReChorus 的双向多阶相似度推荐复现与分析',author='杨雯迪（24334153）、陈诺瑶（24334015）')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    import pymupdf
    pdf=pymupdf.open(output)
    renders=ROOT/'review/pdf_preview'
    renders.mkdir(exist_ok=True)
    for n,page in enumerate(pdf):
        page.get_pixmap(matrix=pymupdf.Matrix(1.1,1.1)).save(renders/f'page_{n+1:02}.png')
    text='\n'.join(p.get_text() for p in pdf)
    for phrase in ('问题背景','MinHash','实验协议','可复现性'):
        if phrase not in text:
            raise ValueError('PDF missing expected text: '+phrase)
    status={'pages':len(pdf),'bytes':output.stat().st_size,'extracted_characters':len(text),
            'embedded_fonts':sorted({f[3] for p in pdf for f in p.get_fonts()}),'rendered_all_pages':True}
    (ROOT/'review/pdf_validation.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
    print(status)

if __name__=='__main__':
    main()
