python test_dealthdr_deephdrvideo.py \
    --opt options/DeAltHDR.yml \
    --weights /hdd2/wjc/code/DeAltHDR_wjc_2/experiments/DeAltHDR_dual_encoder_mixed_training/models/net_g_latest.pth \
    --dataset_root "/hdd2/wjc/dataset/dynamic_RGB_data_2exp_release" \
    --nframes 5 \
    --sensitivity 15.0 \
    --save_vis \
    --hdrvdp_luminance 1000