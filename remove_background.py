from rembg import remove
from PIL import Image

input_path = '/Users/handq2212/DaiHoc/Nam4/LTHTTM/intel-sys-assignment-05/input/bulldog_2.png'
output_path = '/Users/handq2212/DaiHoc/Nam4/LTHTTM/intel-sys-assignment-05/output/bulldog_2.png'

input_image = Image.open(input_path)
output_image = remove(input_image)
output_image.save(output_path)