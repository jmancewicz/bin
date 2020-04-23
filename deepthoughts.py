from PIL import Image
from PIL import ImageFont
from PIL import ImageDraw

size = 512, 512
fg = (200, 200, 200)
bg = (1, 2, 7)

img = Image.new('RGB', size, bg)
draw = ImageDraw.Draw(img)

font = ImageFont.truetype("DejaVuSansMono.ttf", 24)
font = ImageFont.truetype("Manjari-Thin.otf", 36)
font = ImageFont.truetype("Manjari-Regular.otf", 22)
text = 'Get Confident\n Stupid!\n-Rumi'
text = 'If I had to choose between\na planet of ice cream and\nplanet on Mommy,\nI choose a ' \
       'planet of you.\n\n   -Evan'

text = "My Instagram account has been\n" \
       "impersonated as\n\n" \
       "riche_llemancewiczlmft.\n\n" \
       "It's been reported.\n\n" \
       "For those who don't ignore the financial scam,\n" \
       "I hope you win big."

textsize = draw.textsize(text, font=font)
pos = ((size[0] - textsize[0]) / 2, (size[1] - textsize[1]) / 2)
draw.multiline_text(pos, text, fill=fg, anchor=None,
                    align="center", font=font)

pad = 10, 10
font = ImageFont.truetype("DejaVuSansMono.ttf", 12)
font = ImageFont.truetype("Ubuntu-R.ttf", 12)
text = 'Richelle Mancewicz, LMFT'
textsize = draw.textsize(text, font=font)
pos = ((size[0] - textsize[0] - pad[0]), (size[1] - textsize[1] - pad[1]))
draw.text(pos, text, fg, font=font)

img.save('sample-out.jpg')

img.show()
