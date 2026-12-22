from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont
import os

OUT=os.path.expanduser("~/workspace/proactivity/glagoljica-azbuka-puna/Glagoljica_puna_azbuka_svi_fontovi.png")

fonts=[
 ("Shafarik","obla · 2025","/home/hatch/workspace/fonts/shafarik/Shafarik-Regular.ttf"),
 ("BukyVede","obla · znanstvena","/home/hatch/workspace/fonts/glagolitic-specimen/BukyVede-Regular.ttf"),
 ("Menaion","rukopisna","/home/hatch/workspace/fonts/glagolitic-specimen/MenaionUnicode.otf"),
 ("Dilyana","obla · 2005","/home/hatch/workspace/fonts/glagolitic-specimen/dilyan.ttf"),
 ("Noto Sans","uglata · sans","/usr/share/fonts/truetype/noto/NotoSansGlagolitic-Regular.ttf"),
 ("VeleBit","knjiška · HR","/home/hatch/workspace/fonts/glagolitic-specimen/VeleBit-Regular 13.03.2025.ttf"),
 ("Missal DPG","uglata · 1483","/home/hatch/workspace/fonts/glagolitic-specimen/Glagolica Missal DPG.ttf"),
 ("Vinodolski","uglata · zakonik","/home/hatch/workspace/fonts/glagolitic-specimen/Vinodolski Zakon_23112015_signiert.ttf"),
 ("Krčka notarska","kancelarijska","/home/hatch/workspace/fonts/glagolitic-specimen/Krcka_notarska_skola.ttf"),
 ("FreeSerif","serifna · GNU","/home/hatch/workspace/fonts/glagolitic-specimen/FreeSerif.ttf"),
]
cmaps=[]
for name,sub,path in fonts:
    try: cmaps.append(TTFont(path,lazy=True).getBestCmap())
    except Exception: cmaps.append({})

# cp, ime, glas, broj, krcka latin char or None
rows=[
(0x2C00,"az","a","1","A"),(0x2C01,"buki","b","2","B"),(0x2C02,"vjedi","v","3","V"),
(0x2C03,"glagolju","g","4","G"),(0x2C04,"dobrje","d","5","D"),(0x2C05,"jest","e / je","6","E"),
(0x2C06,"živjeti","ž","7","Ž"),(0x2C07,"dzjelo","dz","8",None),(0x2C08,"zemlji","z","9","Z"),
(0x2C09,"iže","i","10","I"),(0x2C0A,"početno iže","i / j","—",None),(0x2C0B,"i","i","20","I"),
(0x2C0C,"đerv","đ / ć / j","30","Đ"),(0x2C0D,"kako","k","40","K"),(0x2C0E,"ljudje","l","50","L"),
(0x2C0F,"mislite","m","60","M"),(0x2C10,"naš","n","70","N"),(0x2C11,"on","o","80","O"),
(0x2C12,"pokoj","p","90","P"),(0x2C13,"rci","r","100","R"),(0x2C14,"slovo","s","200","S"),
(0x2C15,"tvrdo","t","300","T"),(0x2C16,"uk","u","400","U"),(0x2C17,"frt","f","500","F"),
(0x2C18,"hjer","h","600","H"),(0x2C19,"ot","o (omega)","700",None),(0x2C1A,"pe *","?","—",None),
(0x2C1B,"šta","št / ć","800","Ć"),(0x2C1C,"ci","c","900","C"),(0x2C1D,"črv","č","1000","Č"),
(0x2C1E,"ša","š","2000","Š"),(0x2C1F,"jor","poluglas ŭ","—",None),(0x2C20,"jeri","y","—",None),
(0x2C21,"jat","ě / ja","—",None),(0x2C22,"paukasto ha","h (varijanta)","—",None),(0x2C23,"ju","ju","—",None),
(0x2C24,"mali jus","ę (nazalno e)","—",None),(0x2C25,"mali jus s repom","ę (varijanta)","—",None),
(0x2C26,"jo","jo","—",None),(0x2C27,"jotirani mali jus","ję","—",None),(0x2C28,"veliki jus","ǫ (nazalno o)","—",None),
(0x2C29,"jotirani veliki jus","jǫ","—",None),(0x2C2A,"thita","th / f","—",None),(0x2C2B,"ižica","y / i","—",None),
(0x2C2C,"štapić","varijanta","—",None),(0x2C2D,"trokutasti a","a (varijanta)","—",None),
(0x2C2E,"latinično mislite","m (varijanta)","—",None),(0x2C2F,"repati črv","č (varijanta)","—",None),
]

W=2360; left=430; col=(W-left)//10; header=300; rowh=96
H=header+len(rows)*rowh+230
img=Image.new("RGB",(W,H),(250,246,238)); d=ImageDraw.Draw(img)
serif="/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
sans="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
sansb="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
def F(p,s): return ImageFont.truetype(p,s)
d.rectangle([0,0,W,190],fill=(28,22,17))
d.text((36,28),"GLAGOLJICA — PUNA AZBUKA",font=F(serif,64),fill=(232,197,120))
d.text((38,108),"48 Unicode znakova (U+2C00–U+2C2F) po fontovima — uz ime, glas i brojčanu vrijednost",font=F(sans,34),fill=(245,240,230))
d.text((38,150),"Nastavak na abecedu od 30 slova današnjeg hrvatskog: ovdje su i slova koja danas više ne pišemo.",font=F(sans,28),fill=(205,195,180))
# column headers
y0=190
d.rectangle([0,y0,W,header],fill=(226,214,193))
d.text((24,y0+18),"IME SLOVA",font=F(sansb,28),fill=(40,32,24))
d.text((24,y0+56),"glas · broj",font=F(sans,24),fill=(90,78,62))
for i,(name,sub,path) in enumerate(fonts):
    x=left+i*col
    # shrink name if needed
    size=27
    while d.textlength(name,font=F(sansb,size))>col-10 and size>18: size-=1
    d.text((x+col/2,y0+16),name,font=F(sansb,size),fill=(40,32,24),anchor="ma")
    size2=20
    while d.textlength(sub,font=F(sans,size2))>col-8 and size2>14: size2-=1
    d.text((x+col/2,y0+58),sub,font=F(sans,size2),fill=(90,78,62),anchor="ma")

glyph_fonts=[F(path,58) for _,_,path in fonts]
for r,(cp,name,glas,broj,krcka) in enumerate(rows):
    y=header+r*rowh
    if r%2==1: d.rectangle([0,y,W,y+rowh],fill=(243,236,224))
    d.line([0,y+rowh,W,y+rowh],fill=(216,204,184),width=1)
    d.text((24,y+14),name,font=F(sansb,34),fill=(35,28,20))
    d.text((24,y+56),f"{glas}   ·   {broj}",font=F(sans,26),fill=(105,90,70))
    d.line([left-8,y,left-8,y+rowh],fill=(190,168,130),width=2)
    for i in range(10):
        x=left+i*col+col/2; cy=y+rowh/2
        if fonts[i][0].startswith("Krčka"):
            if krcka is None:
                d.text((x,cy),"—",font=F(sans,34),fill=(170,158,140),anchor="mm")
            else:
                d.text((x,cy),krcka,font=glyph_fonts[i],fill=(35,28,20),anchor="mm")
        else:
            if cp not in cmaps[i]:
                d.text((x,cy),"—",font=F(sans,34),fill=(170,158,140),anchor="mm")
            else:
                d.text((x,cy),chr(cp),font=glyph_fonts[i],fill=(35,28,20),anchor="mm")

fy=header+len(rows)*rowh+26
notes=[
"* pe: znak postoji u Unicodeu i fontovi ga crtaju, ali u sačuvanim tekstovima nije nađen — vjerojatno je nastao iz pogrešno pročitanog abecedarija.",
"— znači da taj font nema taj znak. Krčka notarska mapirana je na današnja hrvatska slova, pa povijesna slova bez današnjeg ekvivalenta nema.",
"48 znakova nije 48 slova jedne povijesne azbuke: unutra su i varijante (početno iže, paukasto ha, štapić, trokutasti a, latinično mislite, repati črv).",
"Brojčane vrijednosti prema hrvatskoj tablici azbuke; poredak slova i vrijednosti iznad 1000 u literaturi se mjestimice razlikuju.",
]
for n in notes:
    d.text((36,fy),n,font=F(sans,25),fill=(70,58,44)); fy+=40
img.save(OUT)
print(OUT, img.size)
