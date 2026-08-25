# Example: evaluate images produced by a T2I run
# python eva_imgs.py --image_dir /path/to/generated_images --device 0 --method ominiprompt
CUDA_VISIBLE_DEVICES=0 python eva_imgs.py --image_dir ./generated_images --device 0 --method ominiprompt
