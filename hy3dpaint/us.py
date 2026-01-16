
from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig

try:
    from utils.torchvision_fix import apply_fix

    apply_fix()
except ImportError:
    print("Warning: torchvision_fix module not found, proceeding without compatibility fix")
except Exception as e:
    print(f"Warning: Failed to apply torchvision fix: {e}")

import os
import glob
if __name__ == "__main__":

    max_num_view = 6  # can be 6 to 9
    resolution = 512  # can be 768 or 512

    conf = Hunyuan3DPaintConfig(max_num_view, resolution)
    paint_pipeline = Hunyuan3DPaintPipeline(conf)
    
    # output_mesh_path = paint_pipeline(mesh_path="./vision-texture/obj1/obj1_mesh.obj", image_path="./vision-image/obj1/00000.png")
    # print(f"Output mesh path: {output_mesh_path}")
        # 查找所有obj文件夹
    obj_folders = sorted(glob.glob("./vision-texture/obj*"))
    for obj_folder in obj_folders:
        # 提取obj_id
        obj_id = os.path.basename(obj_folder)  # 例如 "obj48"
        
        # 构建.obj文件路径
        mesh_path = obj_folder+'/'+f'{obj_id}'+ "_mesh.obj"
        
        # 构建对应的图像路径
        image_folder = os.path.join("./vision-image", obj_id)
        # 假设图片是00000.png，如果没有可以根据实际情况调整
        image_path = os.path.join(image_folder, "00006.png")
        
        # 检查文件是否存在
        if os.path.exists(mesh_path) and os.path.exists(image_path):
            print(f"Processing {obj_id}...")
            try:
                output_mesh_path = paint_pipeline(
                    mesh_path=mesh_path, 
                    image_path=image_path
                )
                print(f"{obj_id} - Output mesh path: {output_mesh_path}")
            except Exception as e:
                print(f"Error processing {obj_id}: {e}")
        else:
            print(f"Warning: Files not found for {obj_id}")
            if not os.path.exists(mesh_path):
                print(f"  Missing mesh file: {mesh_path}")
            if not os.path.exists(image_path):
                print(f"  Missing image file: {image_path}")
