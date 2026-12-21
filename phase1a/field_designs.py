"""Original mock commissions using the same source art and copy in each comparison."""

from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .assets import FONT_FILES, FONTS

BRIEFS = (
    "Choose the exhibition landing page you would publish.",
    "Choose the arts magazine cover you would print.",
)
PROJECTS = (
    ("74228", "Market hours", "The rhythms of a city, seen from the street."),
    ("74788", "The vessel", "A study of volume, surface and the space inside."),
    ("79569", "Weather line", "Ink landscapes at the edge of a storm."),
    ("85863", "Stone & light", "Photographs of architecture shaped by the sun."),
    ("78717", "In bloom", "The passing season in Japanese woodblock prints."),
    ("93170", "In motion", "How a sculptor gives a gesture lasting form."),
    ("93937", "Woven time", "Reading a history through fragments of cloth."),
    ("79572", "Tidal forms", "Where water meets the weight of stone."),
    ("74580", "Dress rehearsal", "The drawn line behind a stage costume."),
    ("74859", "Adrift", "Small boats and the immensity of open water."),
    ("75573", "Yellow earth", "An exploration of clay, glaze and fired colour."),
    ("79568", "Wild lines", "Bamboo, birds and the economy of a brushstroke."),
    ("92759", "Balance", "A remarkable meeting of rock and landscape."),
    ("74590", "Garden rooms", "Paths, thresholds and the architecture of a garden."),
    ("78992", "Under flowers", "A close encounter with a world in bloom."),
    ("93171", "Sound & shape", "The gestures and instruments of a musician."),
    ("76522", "Cut in clay", "How a ceramic surface becomes a drawing."),
    ("79005", "Across the bay", "An artist looks across the water to Saint-Malo."),
)
# Fresh artworks for the second packet. Per brief: 3 calibration, 2 reserve, 12 held-out.
PROJECTS_V2 = (
    ("75763", "Pardon day", "A Breton procession in flat, bright colour."),
    ("75575", "Green enamel", "Late Ming porcelain in a coat of green enamel."),
    ("79007", "Rooftops", "Montmartre etched from above the chimneys."),
    ("74627", "Wash day", "Washerwomen at work along a quiet river."),
    ("95135", "Silk garden", "Chrysanthemums woven in fine Chinese tapestry."),
    ("83462", "Open country", "Fields and hedgerows in flat bands of colour."),
    ("74600", "Caravan", "Travellers and camels crossing open desert."),
    ("79596", "Fire & ash", "Ash glaze running down a medieval Japanese jar."),
    ("78718", "Willow pond", "A temple garden in a modern woodblock print."),
    ("86491", "The line", "A bronze crowd waiting for bread."),
    ("95152", "Blossom lattice", "Safavid silk patterned with repeating flowers."),
    ("81391", "Moonrise", "Linen drying in a priory garden at dusk."),
    ("84460", "Cobalt", "Blue-and-white porcelain from the Kangxi era."),
    ("79066", "Harbour trees", "Boats and willows on the water at Amsterdam."),
    ("94004", "River fish", "A bronze fish held sacred in ancient Egypt."),
    ("93966", "Red medallion", "A woven roundel from an early Islamic tunic."),
    ("74630", "The plough", "Four oxen and the slow work of a field."),
    ("80329", "Luncheon", "A grandmother and child in patterned light."),
    ("83459", "Tortoiseshell", "A Song dynasty teabowl and its dappled glaze."),
    ("79000", "Still water", "Mountains and still water in the Lake District."),
    ("74601", "Two boats", "Delacroix sketches sails at Dieppe harbour."),
    ("95136", "Narcissus", "Spring flowers woven in silk tapestry."),
    ("83373", "At work", "A quiet interior in muted, flattened colour."),
    ("79575", "Broken ink", "A coastal landscape in quick, broken ink."),
    ("94658", "Splashes", "Green and blue on a white Abbasid dish."),
    ("79062", "Railway sheds", "Marseille's rail yards in sharp etched line."),
    ("93101", "Portrait head", "A sculptor's study of a woman's face."),
    ("95153", "The niche", "A hanging woven with an arched doorway."),
    ("79582", "Puppies", "Two playful dogs on an Edo period scroll."),
    ("83460", "Night watch", "A pair of owl jars from Han dynasty China."),
    ("79090", "Snow in Paris", "A winter boulevard framed by small scenes."),
    ("93956", "Musicians", "An Egyptian relief of women making music."),
    ("94060", "Palm column", "A small votive capital carved as a palm."),
    ("93189", "Magnolia", "An art pottery jar wrapped in magnolia."),
)
PALETTES = [
    ("#f2eadc", "#24221e", "#a74624"),
    ("#202b34", "#fff1ce", "#edb55b"),
    ("#f6cfb9", "#391d2c", "#984849"),
    ("#dce8dd", "#102e2e", "#376258"),
    ("#dedcf2", "#2c2042", "#57498c"),
    ("#fcf6d9", "#183651", "#265888"),
]
FACES = (
    "playfairdisplay",
    "spacegrotesk",
    "fraunces",
    "oswald",
    "fraunces",
    "barlowcondensed",
    "spacegrotesk",
    "playfairdisplay",
)


@lru_cache(maxsize=512)
def font(name, size):
    return ImageFont.truetype(str(FONTS / name / FONT_FILES[name]), size)


def design(art, project, context, layout, palette, number):
    _, title, deck = project
    bg, ink, accent = PALETTES[palette]
    im = Image.new("RGB", (800, 800), bg)
    d = ImageDraw.Draw(im)
    face = FACES[layout]

    def line(x, y, s, size=20, fg=ink, ff="spacegrotesk"):
        d.text((x, y), s, font=font(ff, size), fill=fg, anchor="lt")

    def headline(x, y, width, sz):
        words = title.upper().split() if layout in (3, 5, 6) else title.split()
        while max(d.textlength(w, font=font(face, sz)) for w in words) > width:
            sz -= 1
        lines = [""]
        for w in words:
            add = (lines[-1] + " " + w).strip()
            if lines[-1] and d.textlength(add, font=font(face, sz)) > width:
                lines.append(w)
            else:
                lines[-1] = add
        for j, s in enumerate(lines):
            line(x, y + int(sz * 1.05) * j, s, sz, ff=face)
        return y + int(sz * 1.05) * len(lines)

    def photo(box, framed=False):
        x, y, w, h = box
        img = ImageOps.fit(art, (w, h), method=Image.Resampling.LANCZOS)
        im.paste(img, (x, y))
        if framed:
            d.rectangle((x, y, x + w - 1, y + h - 1), outline=ink, width=2)

    def rule(y, x=36, end=764):
        d.line((x, y, end, y), fill=ink, width=2)

    web = context == 0
    # A fixed publication identity and project brief across the four alternatives.
    if web:
        line(36, 25, "Orison Gallery", 32, ff="fraunces")
        line(467, 36, "Exhibitions     Journal     Visit", 20)
        rule(79)
        upper, lower = 98, 683
    else:
        line(35, 18, "Common Form", 83, ff="fraunces")
        line(39, 108, "AN INDEPENDENT JOURNAL OF ART & MATERIAL", 16, ff="ibmplexmono")
        line(632, 108, f"ISSUE  {number:02d}", 16, ff="ibmplexmono")
        rule(141)
        upper, lower = 155, 693
    kicker = "NOW ON VIEW" if web else "COVER STORY"
    if layout == 0:
        photo((36, upper, 728, 304))
        line(38, upper + 323, kicker, 17, accent, "ibmplexmono")
        headline(35, upper + 362, 720, 83)
    elif layout == 1:
        photo((386, upper, 378, lower - upper))
        line(37, upper + 38, kicker, 17, accent, "ibmplexmono")
        headline(32, upper + 151, 331, 73)
        d.line((38, lower - 61, 239, lower - 61), fill=accent, width=7)
    elif layout == 2:
        photo((0, upper, 800, lower - upper))
        d.rectangle((26, lower - 168, 610, lower - 17), fill=bg)
        line(44, lower - 149, kicker, 16, accent, "ibmplexmono")
        headline(42, lower - 110, 548, 58)
    elif layout == 3:
        headline(35, upper + 3, 730, 74)
        photo((103, upper + 118, 594, lower - upper - 136), True)
        line(37, lower - 15, kicker, 15, accent, "ibmplexmono")
    elif layout == 4:
        line(38, upper + 5, kicker, 16, accent, "ibmplexmono")
        headline(33, upper + 40, 729, 72)
        photo((36, upper + 155, 481, lower - upper - 164), True)
        photo((531, upper + 196, 232, lower - upper - 244))
    elif layout == 5:
        photo((0, upper, 462, lower - upper))
        d.rectangle((462, upper, 799, lower - 1), fill=ink)
        line(484, upper + 38, kicker, 17, bg, "ibmplexmono")
        # Vertical hierarchy on a narrow contrasting column.
        words = title.upper().split()
        size = 73
        while max(d.textlength(w, font=font(face, size)) for w in words) > 288:
            size -= 1
        for j, w in enumerate(words):
            line(482, upper + 145 + j * (size + 8), w, size, bg, face)
    elif layout == 6:
        d.rectangle((36, upper, 764, upper + 64), fill=ink)
        line(52, upper + 21, kicker, 19, bg, "ibmplexmono")
        photo((36, upper + 80, 728, lower - upper - 196))
        headline(34, lower - 95, 727, 63)
    else:
        photo((83, upper + 12, 635, lower - upper - 42), True)
        d.rectangle((0, lower - 137, 799, lower - 34), fill=bg)
        headline(34, lower - 120, 736, 62)
    rule(711)
    if web:
        line(37, 731, deck, 19)
        d.rounded_rectangle((590, 729, 763, 777), radius=24, fill=ink)
        line(614, 744, "Plan your visit", 19, bg)
        line(38, 769, "Tuesday–Sunday    /    10 AM–6 PM", 15, accent, "ibmplexmono")
    else:
        line(38, 734, deck, 21)
        line(
            38,
            775,
            "ESSAYS     /     IMAGES     /     CONVERSATIONS",
            13,
            accent,
            "ibmplexmono",
        )
    return im
