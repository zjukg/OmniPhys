import os

def count_images_in_folder(folder_path, extensions=None):
    if extensions is None:
        extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp'}
    else:
        extensions = {ext.lower() for ext in extensions}

    count = 0
    try:
        for filename in os.listdir(folder_path):
            if os.path.isfile(os.path.join(folder_path, filename)):
                _, ext = os.path.splitext(filename)
                if ext.lower() in extensions:
                    count += 1
    except FileNotFoundError:
        print(f"文件夹 {folder_path} 不存在。")
        return 0
    except Exception as e:
        print(f"发生错误: {e}")
        return 0

    return count

# 使用示例
folder = "/data/xuyajing/PromptOptimization/prompt_optimization_0827_new/baselines/20251030_204046/test_SD2"  # 替换为你的文件夹路径
num_images = count_images_in_folder(folder)
print(f"文件夹中共有 {num_images} 张图片。")