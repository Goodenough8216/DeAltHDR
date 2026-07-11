python test_dealthdr_deephdrvideo.py \
    --opt options/DeAltHDR.yml \
    --weights /home/zzl/4T/dataset/HDR_Video/Code/DeAltHDR_wjc_2/experiments/DeAltHDR_dual_encoder_mixed_training/models/net_g_latest.pth \
    --dataset_root "/home/zzl/4T/dataset/HDR_Video/DeepHDR Video Dataset/Dynamic/dynamic_RGB_data_2exp_release" \
    --nframes 5 \
    --sensitivity 15.0 \
    --save_vis \
    --hdrvdp_luminance 1000