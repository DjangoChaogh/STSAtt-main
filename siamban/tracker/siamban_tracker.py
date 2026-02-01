from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import cv2
from copy import deepcopy
import numpy as np
import torch
from siamban.core.config import cfg
from siamban.tracker.base_tracker import SiameseTracker
from siamban.utils.bbox import corner2center, center2corner, Center, IoU
from siamban.datasets.point_target import PointTarget


class SiamBANTracker(SiameseTracker):
    def __init__(self, model):
        super(SiamBANTracker, self).__init__()
        self.score_size = (cfg.TRACK.INSTANCE_SIZE - cfg.TRACK.EXEMPLAR_SIZE) // \
            cfg.POINT.STRIDE + 1 + cfg.TRACK.BASE_SIZE
        hanning = np.hanning(self.score_size)
        window = np.outer(hanning, hanning)
        self.cls_out_channels = cfg.BAN.KWARGS.cls_out_channels
        self.window = window.flatten()
        self.points = self.generate_points(cfg.POINT.STRIDE, self.score_size)
        self.model = model
        self.model.eval()
        self.point_target = PointTarget()

    def generate_points(self, stride, size):
        ori = - (size // 2) * stride
        x, y = np.meshgrid([ori + stride * dx for dx in np.arange(0, size)],
                           [ori + stride * dy for dy in np.arange(0, size)])
        points = np.zeros((size * size, 2), dtype=np.float32)
        points[:, 0], points[:, 1] = x.astype(np.float32).flatten(), y.astype(np.float32).flatten()

        return points

    def _convert_bbox(self, delta, point):
        delta = delta.permute(1, 2, 3, 0).contiguous().view(4, -1)
        delta = delta.detach().cpu().numpy()

        delta[0, :] = point[:, 0] - delta[0, :]
        delta[1, :] = point[:, 1] - delta[1, :]
        delta[2, :] = point[:, 0] + delta[2, :]
        delta[3, :] = point[:, 1] + delta[3, :]
        delta[0, :], delta[1, :], delta[2, :], delta[3, :] = corner2center(delta)
        return delta

    def _convert_score(self, score):
        if self.cls_out_channels == 1:
            score = score.permute(1, 2, 3, 0).contiguous().view(-1)
            score = score.sigmoid().detach().cpu().numpy()
        else:
            score = score.permute(1, 2, 3, 0).contiguous().view(self.cls_out_channels, -1).permute(1, 0)
            score = score.softmax(1).detach()[:, 1].cpu().numpy()
        return score

    def _bbox_clip(self, cx, cy, width, height, boundary):
        cx = max(0, min(cx, boundary[1]))
        cy = max(0, min(cy, boundary[0]))
        width = max(10, min(width, boundary[1]))
        height = max(10, min(height, boundary[0]))
        return cx, cy, width, height

    def init(self, img, bbox):
        """
        args:
            img(np.ndarray): BGR image
            bbox: (x, y, w, h) bbox
        """
        self.center_pos = np.array([bbox[0]+(bbox[2]-1)/2,
                                    bbox[1]+(bbox[3]-1)/2])
        self.size = np.array([bbox[2], bbox[3]])

        # calculate z crop size
        w_z = self.size[0] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        h_z = self.size[1] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        s_z = round(np.sqrt(w_z * h_z))

        # calculate channle average
        self.channel_average = np.mean(img, axis=(0, 1))

        # get crop
        z_crop = self.get_subwindow(img, self.center_pos,
                                    cfg.TRACK.EXEMPLAR_SIZE,
                                    s_z, self.channel_average)
        self.model.template(z_crop)

    def track(self, img):
        """
        args:
            img(np.ndarray): BGR image
        return:
            bbox(list):[x, y, width, height]
        """
        w_z = self.size[0] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        h_z = self.size[1] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        s_z = np.sqrt(w_z * h_z)
        scale_z = cfg.TRACK.EXEMPLAR_SIZE / s_z
        s_x = s_z * (cfg.TRACK.INSTANCE_SIZE / cfg.TRACK.EXEMPLAR_SIZE)
        x_crop = self.get_subwindow(img, self.center_pos,
                                    cfg.TRACK.INSTANCE_SIZE,
                                    round(s_x), self.channel_average)

        outputs = self.model.track(x_crop)

        score = self._convert_score(outputs['cls'])
        pred_bbox = self._convert_bbox(outputs['loc'], self.points)

        def change(r):
            return np.maximum(r, 1. / r)

        def sz(w, h):
            pad = (w + h) * 0.5
            return np.sqrt((w + pad) * (h + pad))

        # scale penalty
        s_c = change(sz(pred_bbox[2, :], pred_bbox[3, :]) /
                     (sz(self.size[0]*scale_z, self.size[1]*scale_z)))

        # aspect ratio penalty
        r_c = change((self.size[0]/self.size[1]) /
                     (pred_bbox[2, :]/pred_bbox[3, :]))
        penalty = np.exp(-(r_c * s_c - 1) * cfg.TRACK.PENALTY_K)
        pscore = penalty * score

        # window penalty
        pscore = pscore * (1 - cfg.TRACK.WINDOW_INFLUENCE) + \
            self.window * cfg.TRACK.WINDOW_INFLUENCE
        best_idx = np.argmax(pscore)
        bbox = pred_bbox[:, best_idx] / scale_z
        lr = penalty[best_idx] * score[best_idx] * cfg.TRACK.LR

        cx = bbox[0] + self.center_pos[0]
        cy = bbox[1] + self.center_pos[1]

        # smooth bbox
        width = self.size[0] * (1 - lr) + bbox[2] * lr
        height = self.size[1] * (1 - lr) + bbox[3] * lr

        # clip boundary
        cx, cy, width, height = self._bbox_clip(cx, cy, width,
                                                height, img.shape[:2])

        # udpate state
        self.center_pos = np.array([cx, cy])
        self.size = np.array([width, height])

        bbox = [cx - width / 2,
                cy - height / 2,
                width,
                height]
        best_score = score[best_idx]
        return {
                'bbox': bbox,
                'best_score': best_score
               }

    def get_data(self, img, bbox):
        self.center_pos = np.array([bbox[0] + (bbox[2] - 1) / 2,
                                    bbox[1] + (bbox[3] - 1) / 2])
        self.size = np.array([bbox[2], bbox[3]])

        w_z = self.size[0] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        h_z = self.size[1] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        s_z = round(np.sqrt(w_z * h_z))
        self.channel_average = np.mean(img, axis=(0, 1))
        scale_z = cfg.TRACK.EXEMPLAR_SIZE / s_z
        s_x = s_z * (cfg.TRACK.INSTANCE_SIZE / cfg.TRACK.EXEMPLAR_SIZE)

        z_crop = self.get_subwindow(img, self.center_pos,
                                    cfg.TRACK.EXEMPLAR_SIZE,
                                    s_z, self.channel_average)
        x_crop = self.get_subwindow(img, self.center_pos,
                                    cfg.TRACK.INSTANCE_SIZE,
                                    round(s_x), self.channel_average)

        imh, imw = x_crop.shape[2:]
        cx, cy = imw // 2, imh // 2
        w = bbox[2] * scale_z
        h = bbox[3] * scale_z
        gt_bbox = center2corner(Center(cx, cy, w, h))
        # vis
        # x_crop_vis = x_crop.squeeze().permute(1, 2, 0).cpu().detach().numpy().astype(np.uint8)
        # gt_bbox = list(map(int, gt_bbox))
        # cv2.rectangle(x_crop_vis, (gt_bbox[0], gt_bbox[1]),
        #               (gt_bbox[2], gt_bbox[3]), (0, 255, 0), 3)
        # cv2.imshow('test', x_crop_vis)
        # cv2.waitKey(1)

        cls, delta, delta_weight = self.point_target(gt_bbox, cfg.TRAIN.OUTPUT_SIZE)

        return {
            'template': z_crop,
            'search': x_crop,
            'label_cls': torch.from_numpy(cls),
            'label_loc': torch.from_numpy(delta),
            'label_loc_weight': torch.from_numpy(delta_weight),
            'bbox': np.array(gt_bbox)
        }

    def sparse_attack(self, img, bbox):
        mod_pixel_num = 1664  # 4839 2419 1210 605 303
        iter_num = 100
        eps = 16
        alpha = 2
        loc_weight = 10

        data = self.get_data(img, bbox)
        adv_data = deepcopy(data)
        adv_data['template'].requires_grad = True
        self.model.eval()

        def backpp(loss, z_adv):
            self.model.zero_grad()
            if z_adv.grad is not None:
                z_adv.grad.data.fill_(0)
            loss.backward()
            return z_adv.grad.reshape(-1)

        def ASM(adv_data):
            z_adv = adv_data['template']
            pos_loss, _ = self.model.score_loss(adv_data, flag='asm')
            pos_grad = backpp(pos_loss, z_adv)
            pos_grad = deepcopy(pos_grad)
            _, neg_loss = self.model.score_loss(adv_data, flag='asm')
            neg_grad = backpp(neg_loss, z_adv)

            zero_index = torch.nonzero(neg_grad * pos_grad >= 0, as_tuple=False)
            Amap = neg_grad * (pos_grad.abs())
            Amap[zero_index] = 0
            return Amap

        def where(cond, x, y):
            cond = cond.float()
            return (cond * x) + ((1 - cond) * y)

        Amap = ASM(adv_data)
        vals, top_k_idx = torch.abs(Amap).topk(k=mod_pixel_num, dim=0, largest=True, sorted=True)

        z = data['template'].reshape(-1)
        for i in range(iter_num):
            cls_loss, loc_loss = self.model.score_loss(adv_data, flag='loss')
            loss = cls_loss + loc_weight*loc_loss
            # loss = cls_loss

            z_adv = adv_data['template']
            adv_grad = backpp(loss, z_adv)
            adv_grad = where((adv_grad > 0) | (adv_grad < 0), adv_grad, 0)
            adv_grad = torch.sign(adv_grad)
            z_adv = z_adv.reshape(-1)
            with torch.no_grad():
                z_adv[top_k_idx] = (z_adv[top_k_idx] - alpha * adv_grad[top_k_idx]).detach_()
                # z_adv = (z_adv - alpha * adv_grad).detach_()

            z_adv = where(z_adv > z + eps, z + eps,
                          z_adv)
            z_adv = where(z_adv < z - eps, z - eps,
                          z_adv)
            z_adv = z_adv.reshape(adv_data['template'].shape[0], adv_data['template'].shape[1],
                                  adv_data['template'].shape[2], adv_data['template'].shape[3])
            z_adv = torch.clamp(z_adv, min=0, max=255).detach_()
            z_adv.requires_grad = True
            adv_data['template'] = z_adv
            print('epoch={} cls_loss={} loc_loss={} total_loss={}'.format(i, cls_loss, loc_loss, loss))

        self.model.template(z_adv)


    def sparse_attack_opt(self, img, bbox):
        outer_num = 100
        inter_num = 50
        mask = None
        mod_num_per_epoch = 50
        eps = 16
        alpha = 2
        loc_weight = 2

        data = self.get_data(img, bbox)
        adv_data = deepcopy(data)
        adv_data['template'].requires_grad = True
        self.model.eval()
        z = data['template'].reshape(-1)
        gt_bbox = data['bbox']

        def iou_cal(x_crop, gt_bbox, pred_bbox_):
            imh, imw = x_crop.shape[2:]
            im_cx, im_cy = imw // 2, imh // 2
            cx = pred_bbox_[0] + im_cx
            cy = pred_bbox_[1] + im_cy
            w = pred_bbox_[2]
            h = pred_bbox_[3]
            pred_bbox = center2corner(Center(cx, cy, w, h))
            iou_score = IoU(pred_bbox, gt_bbox)
            return iou_score

        def backpp(loss, z_adv):
            self.model.zero_grad()
            if z_adv.grad is not None:
                z_adv.grad.data.fill_(0)
            loss.backward()
            return z_adv.grad.reshape(-1)

        def ASM(adv_data):
            z_adv = adv_data['template']
            pos_loss, _ = self.model.score_loss(adv_data, flag='asm')
            pos_grad = backpp(pos_loss, z_adv)
            pos_grad = deepcopy(pos_grad)
            _, neg_loss = self.model.score_loss(adv_data, flag='asm')
            neg_grad = backpp(neg_loss, z_adv)

            zero_index = torch.nonzero(neg_grad * pos_grad >= 0, as_tuple=False)
            Amap = neg_grad * (pos_grad.abs())
            Amap[zero_index] = 0
            return Amap

        def where(cond, x, y):
            cond = cond.float()
            return (cond * x) + ((1 - cond) * y)

        for oi in range(outer_num):
            Amap = ASM(adv_data)
            if mask!=None:
                Amap[mask] = float('inf')
            vals, top_k_idx = torch.abs(Amap).topk(k=mod_num_per_epoch * (oi + 1), dim=0, largest=True, sorted=True)
            mask = top_k_idx

            for ii in range(inter_num):
                cls_loss, loc_loss = self.model.score_loss(adv_data, flag='loss')
                loss = cls_loss + loc_weight * loc_loss

                z_adv = adv_data['template']
                adv_grad = backpp(loss, z_adv)
                adv_grad = where((adv_grad > 0) | (adv_grad < 0), adv_grad, 0)
                adv_grad = torch.sign(adv_grad)
                z_adv = z_adv.reshape(-1)
                with torch.no_grad():
                    z_adv[top_k_idx] = (z_adv[top_k_idx] - alpha * adv_grad[top_k_idx]).detach_()
                    # z_adv = (z_adv - alpha * adv_grad).detach_()

                z_adv = where(z_adv > z + eps, z + eps,
                              z_adv)
                z_adv = where(z_adv < z - eps, z - eps,
                              z_adv)
                z_adv = z_adv.reshape(adv_data['template'].shape[0], adv_data['template'].shape[1],
                                      adv_data['template'].shape[2], adv_data['template'].shape[3])
                z_adv = torch.clamp(z_adv, min=0, max=255).detach_()
                z_adv.requires_grad = True
                adv_data['template'] = z_adv
                print('epoch={} iter={} cls_loss={} loc_loss={} total_loss={}'.format(oi, ii, cls_loss, loc_loss, loss))

            self.model.template(z_adv)
            outputs = self.model.track(data['search'])

            score = self._convert_score(outputs['cls'])
            pred_bbox = self._convert_bbox(outputs['loc'], self.points)

            best_idx = np.argmax(score)
            best_score = score[best_idx]
            iou_score = iou_cal(data['search'], gt_bbox, pred_bbox[:, best_idx])
            print('cls_score={} IoU={} '.format(best_score, iou_score))
            if (best_score < 0.1) or (iou_score < 0.1):
                break

        return data['template'], adv_data['template'], top_k_idx.shape[0]