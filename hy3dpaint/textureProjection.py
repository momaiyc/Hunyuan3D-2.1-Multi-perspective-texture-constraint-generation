from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
import os
import glob
import numpy as np
from PIL import Image
import torch
import gc  # 引入垃圾回收模块

try:
    from utils.torchvision_fix import apply_fix
    apply_fix()
except ImportError:
    pass
except Exception as e:
    print(f"Warning: Fix failed {e}")

if __name__ == "__main__":
    # ================= 配置区域 =================
    # MAX_NUM_VIEW: 建议 4。
    # 4 张图正好对应 0, 90, 180, 270 度，覆盖最全面且显存占用可控。
    MAX_NUM_VIEW = 3
    RESOLUTION = 768 
    
    conf = Hunyuan3DPaintConfig(MAX_NUM_VIEW, RESOLUTION)
    paint_pipeline = Hunyuan3DPaintPipeline(conf)
    
    # 查找所有obj文件夹
    obj_folders = sorted(glob.glob("./vision-texture/obj*"))
    
    print(f"Found {len(obj_folders)} objects.")

    for obj_folder in obj_folders:
        obj_id = os.path.basename(obj_folder)  # "obj1"
        
        # 1. 获取 Mesh 路径
        mesh_path = os.path.join(obj_folder, f"{obj_id}_mesh.obj")
        
        # 2. 获取图片文件夹
        image_folder = os.path.join("./vision-image", obj_id)
        
        # 获取该物体下的所有图片并排序
        all_images = sorted(glob.glob(os.path.join(image_folder, "*.png")))
        
        # 检查文件是否存在
        if os.path.exists(mesh_path) and len(all_images) > 0:
            print(f"\n=============================================")
            print(f"Processing {obj_id}...")
            print(f"  > Total images found: {len(all_images)}")
            
            try:
                # ================= 动态采样逻辑 (修复了硬编码问题) =================
                # 1. 均匀采样索引
                # 比如有30张图，要取4张，linspace会自动算出类似 [0, 10, 20, 29] 的索引
                indices = np.linspace(0, len(all_images) - 1, MAX_NUM_VIEW, dtype=int)
                
                # 2. 获取对应的图片路径
                selected_image_paths = [all_images[i] for i in indices]
                print(f"  > Selected indices: {indices}")

                # 3. 计算对应的方位角 (Azimuths)
                # 假设所有图片均匀分布在 360 度圆周上
                # 公式: 角度 = 索引 * (360 / 图片总数)
                total_imgs = len(all_images)
                custom_azims = [(i * (360.0 / total_imgs)) for i in indices]
                
                # 4. 设置俯仰角 (Elevations)
                # 假设是平视拍摄 (0度)
                custom_elevs = [0] * len(custom_azims)

                print(f"  > Custom Azimuths: {[round(a, 1) for a in custom_azims]}")

                # 5. 准备 Style 参考图
                # 为了防止 OOM，这里只取列表中的第一张（通常是正面）作为风格参考
                # AI 会学习这张图的材质，然后贴到上面计算出的那 4 个角度去
                best_image = Image.open(selected_image_paths[0]).convert("RGB")

                # ================= 调用 Pipeline =================
                output_mesh_path = paint_pipeline(
                    mesh_path=mesh_path, 
                    image_path=best_image,     # 传入单张图片作为 Style
                    use_remesh=True,
                    save_glb=True,
                    custom_azims=custom_azims, # 【关键】强制 AI 在这 4 个角度生成
                    custom_elevs=custom_elevs  # 【关键】强制俯仰角
                )
                
                print(f"  [Success] Saved to: {output_mesh_path}")
                                
            except Exception as e:
                print(f"  [Error] Processing {obj_id}: {e}")
                import traceback
                traceback.print_exc()
            
            finally:
                # ========================================================
                # 【内存/显存清理核心代码】
                # 无论成功还是失败，都会执行这里
                # ========================================================
                print(f"  [Cleanup] Releasing memory for {obj_id}...")
                
                # 1. 删除大对象引用
                if 'best_image' in locals(): del best_image
                if 'output_mesh_path' in locals(): del output_mesh_path
                
                # 2. 强制 Python 垃圾回收 (清理 CPU 内存)
                gc.collect()
                
                # 3. 强制 PyTorch 清理显存 (清理 GPU 内存)
                torch.cuda.empty_cache()
                
                # 4. 可选: 打印当前显存占用情况以供调试
                # print(f"  [VRAM] Allocated: {torch.cuda.memory_allocated()/1024**2:.2f} MB")
        
        else:
            print(f"Skipping {obj_id} (Files missing)")

    print("\nAll tasks finished.")