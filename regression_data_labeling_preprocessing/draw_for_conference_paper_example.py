import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
plt.rcParams['pdf.fonttype']=42
import os
import struct

mpl.use('TkAgg')
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "Times New Roman",
    "font.serif": ["Computer Modern"],
    "text.latex.preamble": ['\\usepackage{amsmath}']
})

SMALL_SIZE = 10
MEDIUM_SIZE = 14
BIGGER_SIZE = 14
plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title
cb_color = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7"]

pre_path = 'C:/Users/yan/Desktop/figures/video素材/2023-9-15-22-10-final2/2023-9-18-17-10/'


# logging_6x1 = ['log_error','log_F_ext','log_F_ext_K','log_F_ext_filtered','log_x_d']
logging_6x1 = ['log_error', 'log_ati_K']
# reading log_error
for name in logging_6x1:
    filename = pre_path+name+'.bin'
    exec("%s = []" % name)
    f = open(filename, "rb")
    with open(filename, mode="rb") as f:
        # # 移至指定字节位置
        # f.seek(8)
        a = f.read(4)
        length = struct.unpack("i", a)
        a = f.read(4)
        total_size = struct.unpack("i", a)
        print(length)
        print(total_size)
        # 读入 16 个字节
        for i in range(length[0]):
            a = f.read(48)
            # # 打印 a 类型 bytes
            # print(type(a))
            # # 打印 a 内字节数目
            # print(len(a))
            # # 打印 a 内数据，以 16 进制数显示
            # print(a)
            # 16 个字节解析为 4 个 unsigned short 数据和 2 个 unsigned int 数据，字节排序为小端，返回元组
            val_tuple = struct.unpack("dddddd", a) # 如果解析 1 个数据，则应当读取与数据存储空间大小一致的字节数目，unpack 仍返回元组
            # 将元组转为 list
            exec("%s.append(list(val_tuple))" % name)
print("6x1 data is loaded.")

# logging_3x1 = ['log_ati_K']
# # logging_1 = ['log_t','log_a_h','log_a_f','log_a_p','log_kd1']
# # reading log_error
# for name in logging_3x1:
#     filename = pre_path+name+'.bin'
#     exec("%s = []" % name)
#     f = open(filename, "rb")
#     with open(filename, mode="rb") as f:
#         a = f.read(4)
#         length = struct.unpack("i", a)
#         a = f.read(4)
#         total_size = struct.unpack("i", a)
#         print(length)
#         print(total_size)
#         for i in range(length[0]):
#             a = f.read(24)
#             val_tuple = struct.unpack("ddd", a)
#             exec("%s.append(list(val_tuple))" % name)
# print("3x1 data is loaded.")

# logging_1 = ['log_t','log_a_h','log_a_f','log_a_p','log_kd1','log_kd2','log_progress_time','log_state','log_recovery_start_time']
logging_1 = ['log_t','log_state','log_ns_state','log_a_n','log_a_b']
# logging_1 = ['log_t','log_a_h','log_a_f','log_a_p','log_kd1']
# reading log_error
for name in logging_1:
    filename = pre_path+name+'.bin'
    exec("%s = []" % name)
    f = open(filename, "rb")
    with open(filename, mode="rb") as f:
        a = f.read(4)
        length = struct.unpack("i", a)
        a = f.read(4)
        total_size = struct.unpack("i", a)
        print(length)
        print(total_size)
        for i in range(length[0]):
            a = f.read(8)
            val_tuple = struct.unpack("d", a)
            exec("%s.append(list(val_tuple))" % name)
print("1 data is loaded.")

# import pdb; pdb.set_trace()

# logging_1 = ['log_t','log_a_h','log_a_f','log_a_p','log_kd1']
# # reading log_error
# for name in logging_1:
#     filename = pre_path+name+'.bin'
#     exec("%s = []" % name)
#     f = open(filename, "rb")
#     with open(filename, mode="rb") as f:
#         a = f.read(4)
#         length = struct.unpack("i", a)
#         a = f.read(4)
#         total_size = struct.unpack("i", a)
#         print(length)
#         print(total_size)
#         for i in range(length[0]):
#             a = f.read(8)
#             val_tuple = struct.unpack("d", a)
#             exec("%s.append(list(val_tuple))" % name)
# print("1 data is loaded.")


log_t = np.array(log_t).reshape(-1,)
log_t = log_t - log_t[0]

# timeline
# -----------------------------------------------
t_start = 0
t_end = log_t.shape[0]
t_total = (t_end - t_start)/100
idx_start = round((t_start / log_t[-1]) * log_t.shape[0])
idx_end = round((t_end / log_t[-1]) * log_t.shape[0])
log_t = log_t[idx_start:idx_end]
log_t = log_t - log_t[0]

plot_interval = 1
# -----------------------------------------------


fig, axs = plt.subplots(4, 1, sharex=True, figsize=(6.82, 5))

# plot ee error
# -----------------------------------------------
log_error = np.array(log_error).reshape(-1, 6)
log_error = log_error[idx_start:idx_end, :]
print("log_error: ", log_error.shape)
plt.subplot(3, 1, 1)
# plt.xlim(0,257.55)
plt.xlim(0, t_total)
a_limy = [-0.05, 0.05]
plt.ylim(a_limy)
for i in range(3):
    plt.plot(log_t[::plot_interval], log_error[::plot_interval, i], cb_color[i])
# plt.xticks([])
plt.grid()
# plt.legend(['x','y','z'], ncol=3, bbox_to_anchor=(1.13, 0.5), loc="lower center ")
plt.legend(['x','y','z'], ncol=3, loc="lower center")
# plt.ylabel("error/m")
plt.ylabel("$\\tilde{\\textbf{\\textit{x}}}/\\mathrm{m}$")  # use latex
# -----------------------------------------------

# plot ati force fz
# -----------------------------------------------
log_ati_K = np.array(log_ati_K).reshape(-1, 6)
log_ati_K = log_ati_K[idx_start:idx_end, :]
print("log_ati_K: ", log_ati_K.shape)
plt.subplot(3, 1, 2)
plt.xlim(0, t_total)
a_limy = [-15.5, 0.5]
plt.ylim(a_limy)
plt.yticks([-15, -10, -8, -5, 0])
plt.plot(log_t[::plot_interval], log_ati_K[::plot_interval, 2], cb_color[2])
plt.hlines(-8, 0, t_total, linestyles="-.", color="black")
# plt.xticks([])
# axs.set_xticklabels([])
plt.grid()
# plt.ylabel("$f_z/N$")
plt.ylabel("$f_z/\mathrm{N}$")  # use latex
# -----------------------------------------------

# plot a_n and a_b
# -----------------------------------------------
log_a_b = np.array(log_a_b).reshape(-1,)
log_a_b = log_a_b[idx_start:idx_end]
print("log_a_b: ", log_a_b.shape)
log_a_n = np.array(log_a_n).reshape(-1,)
log_a_n = log_a_n[idx_start:idx_end]
print("log_a_n: ", log_a_n.shape)
plt.subplot(3, 1, 3)
plt.xlim(0, t_total)
a_limy = [-0.05, 1.05]
plt.ylim(a_limy)
plt.plot(log_t[::plot_interval], log_a_n[::plot_interval], cb_color[3])
plt.plot(log_t[::plot_interval], log_a_b[::plot_interval], cb_color[4])
plt.xlabel('$t/s$')
plt.legend(['$a_n$','$a_b$'], ncol=1, bbox_to_anchor=(1.15, 0.5), loc="upper center")


plt.fill_betweenx(a_limy, 4.329, 8.558, facecolor=cb_color[4], alpha=0.3)
plt.fill_betweenx(a_limy, 18.228, 19.436, facecolor=cb_color[3], alpha=0.3)
plt.fill_betweenx(a_limy, 19.735, 20.241, facecolor=cb_color[4], alpha=0.3)
plt.fill_betweenx(a_limy, 28.592, 29.797, facecolor=cb_color[3], alpha=0.3)
plt.fill_betweenx(a_limy, 42.067, 45.598, facecolor=cb_color[4], alpha=0.3)
plt.fill_betweenx(a_limy, 56.642, 57.646, facecolor=cb_color[3], alpha=0.3)
plt.fill_betweenx(a_limy, 57.446, 58.642, facecolor=cb_color[4], alpha=0.3)

plt.grid()
plt.ylabel("$a_n$")
# plt.ylabel("$a_n$")  # use latex
# -----------------------------------------------

# # plot state
# # -----------------------------------------------
# fig, axs = plt.subplots(2, 1, sharex=True, figsize=(6.82, 5))

# log_state = np.array(log_state).reshape(-1,)
# log_state = log_state[idx_start:idx_end]
# print("log_state: ", log_state.shape)
# log_ns_state = np.array(log_ns_state).reshape(-1,)
# log_ns_state = log_ns_state[idx_start:idx_end]
# print("log_ns_state: ", log_ns_state.shape)
# plt.subplot(2, 1, 1)
# plt.xlim(0, t_total)
# a_limy = [-0.05, 3.05]
# plt.ylim(a_limy)
# plt.plot(log_t[::plot_interval], log_state[::plot_interval], cb_color[0])

# plt.subplot(2, 1, 2)
# plt.xlim(0, t_total)
# a_limy = [-0.05, 3.05]
# plt.ylim(a_limy)
# plt.plot(log_t[::plot_interval], log_ns_state[::plot_interval], cb_color[1])
# plt.grid()
# # plt.ylabel("$a_n$")  # use latex
# # -----------------------------------------------

plt.tight_layout()
plt.show()
# plt.savefig("./plot.pdf")
exit(0)


fig, axs = plt.subplots(7, 1, sharex=True, figsize=(6.82, 8))
# fig = plt.figure(tight_layout=True, figsize=(6.8, 8))
fig.subplots_adjust(left=None, bottom=None, right=None, top=None, wspace=None, hspace=0.1)
# gs = gridspec.GridSpec(5, 2)
# plt.legend(color="green", label="weight mode",loc='centerleft')
# ax1 = fig.add_subplot(gs[0, :])
plt.subplot(7, 1, 1)
# plt.xlim(-0,152.652)
# plt.ylim(-0.05,1.05)
plt.margins(x=0)
a_limy=[-0.1,1.1]
plt.ylim(a_limy)
plt.fill_betweenx(a_limy, 0, 9.189, facecolor='green', alpha=0.3)
plt.fill_betweenx(a_limy, 9.189, 14.19, facecolor='yellow', alpha=0.3)
plt.fill_betweenx(a_limy, 14.19, 34.1525, facecolor='red', alpha=0.3)
plt.fill_betweenx(a_limy, 34.1525, 41.5782, facecolor='yellow', alpha=0.3)
plt.fill_betweenx(a_limy, 41.5782, 45.5793, facecolor='red', alpha=0.3)
plt.fill_betweenx(a_limy, 50.7516, 45.5793, facecolor='yellow', alpha=0.3)
plt.fill_betweenx(a_limy, 50.7516, 51.5359, facecolor='red', alpha=0.3)
plt.fill_betweenx(a_limy, 52.1257, 51.5359, facecolor='yellow', alpha=0.3)
plt.fill_betweenx(a_limy, 52.1257, 52.8463, facecolor='cyan', alpha=0.3)
plt.fill_betweenx(a_limy, 53.6609, 52.8463, facecolor='yellow', alpha=0.3) 
plt.fill_betweenx(a_limy, 53.6609, 58.32, facecolor='cyan', alpha=0.3) 
plt.fill_betweenx(a_limy, 65.6795, 58.32, facecolor='yellow', alpha=0.3) 
plt.fill_betweenx(a_limy, 65.6795, 67.8214, facecolor='red', alpha=0.3)
plt.fill_betweenx(a_limy, 79.6105, 67.8214, facecolor='yellow', alpha=0.3)
plt.fill_betweenx(a_limy, 79.6105, 80.0618, facecolor='cyan', alpha=0.3)
plt.fill_betweenx(a_limy, 81.0815, 80.0618, facecolor='yellow', alpha=0.3)
plt.fill_betweenx(a_limy, 81.0815, 92.2474, facecolor='cyan', alpha=0.3)
plt.fill_betweenx(a_limy, 92.3522, 92.2474, facecolor='yellow', alpha=0.3)
plt.fill_betweenx(a_limy, 92.3522, 92.78, facecolor='cyan', alpha=0.3)
plt.fill_betweenx(a_limy, 117.302, 92.78, facecolor='yellow', alpha=0.3)
plt.fill_betweenx(a_limy, 117.302, 117.50, facecolor='red', alpha=0.3)
plt.fill_betweenx(a_limy, 122.464, 117.50, facecolor='yellow', alpha=0.3)
plt.fill_betweenx(a_limy, 122.464, 147.42, facecolor='red', alpha=0.3)
plt.fill_betweenx(a_limy, 152.411, 147.42, facecolor='yellow', alpha=0.3)
plt.fill_betweenx(a_limy, 152.411, 152.652, facecolor='red', alpha=0.3)
plt.plot(log_t[::10],log_a_h[::10])
plt.grid()
plt.ylabel("$a_h$")


# ax2 = fig.add_subplot(gs[1, :], sharex=ax1)
plt.subplot(7, 1, 2)
# plt.xlim(-0,152.652)
plt.ylim(a_limy)
plt.plot(log_t[::10], log_a_p[::10], cb_color[2])
plt.grid()
plt.ylabel("$a_p$")
# plt.title("${a_p}$",fontsize=15)

# ax = fig.add_subplot(gs[2, :], sharex=ax1)
plt.subplot(7, 1, 3)
# plt.xlim(-0,152.652)
plt.ylim(a_limy)
plt.plot(log_t[::10],log_a_f[::10], cb_color[2])
plt.grid('on')
# plt.xlabel("$t/\mathrm{s}$")
plt.ylabel("$a_f$")
# plt.title("${a_f}$",fontsize=15)
# plt.savefig('1_1.pdf',bbox_inches='tight',dpi=fig.dpi,pad_inches=0.0)


# ax = fig.add_subplot(gs[4, 1])
plt.subplot(7, 1, 4)
# plt.xlim(-0,152.652)
# plt.ylim(-0.05,400)
plt.plot(log_t[::10],log_kd1[::10], cb_color[2])
plt.grid('on')
# plt.xlabel("$t/\mathrm{s}$")
# plt.ylabel("$K_{d1}$",fontsize=15,rotation='horizontal',labelpad=8,y=0.3)
plt.ylabel("$k_{d1}/\\mathrm{N\\cdot{m^{-1}}}$")
# plt.yticks(np.arange(0, max(np.array(log_kd1)), max(np.array(log_kd1))))
# plt.yticks(np.arange(0, 401, 400))
# plt.title("$K_{d1}$",fontsize=15)
# plt.savefig('kd1.pdf',bbox_inches='tight',dpi=fig.dpi,pad_inches=0.0)
# plt.savefig("./1.pdf")


# ax = fig.add_subplot(gs[3, 1])
plt.subplot(7, 1, 5)
# plt.plot(log_t[::10],np.array(log_error)[::10,:3], color=cb_color[:3])
for i in range(3): plt.plot(log_t[::10],np.array(log_error)[::10,i], cb_color[i]) 
plt.grid('on')
plt.legend(['x','y','z'], ncol=3)
plt.grid('on')
# plt.xlabel("$t/\mathrm{s}$")
plt.ylabel("$\\tilde{\\textbf{\\textit{x}}}/\\mathrm{m}$")
# plt.xlim(0,152.652)
# plt.ylim(-0.06,0.06)
# plt.savefig('error.pdf',bbox_inches='tight',dpi=fig.dpi,pad_inches=0.0)
# plt.savefig("./error.pdf")


# ax = fig.add_subplot(gs[3, 0])
plt.subplot(7, 1, 6)
# plt.plot(log_t[::10],np.array(log_x_d)[::10,:3], color=cb_color[:3])
for i in range(3): plt.plot(log_t[::10],np.array(log_x_d)[::10,i], cb_color[i])
plt.grid('on')
plt.legend(['x','y','z'], ncol=3)
plt.grid('on')
# plt.xlabel("$t/\mathrm{s}$")
plt.ylabel("$\\textbf{\\textit{x}}_d/\\mathrm{m}$")
# plt.xlim(0,152.652)
# plt.ylim(-0.06,0.7)
# plt.savefig('x_d.pdf',bbox_inches='tight',dpi=fig.dpi,pad_inches=0.0)
# plt.savefig("./x_d.pdf")

# ax = fig.add_subplot(gs[4, 0])
plt.subplot(7, 1, 7)
plt.plot(log_t[::10],np.array(log_F_ext_K)[::10,2], cb_color[3])
plt.grid('on')
# plt.xlim(-0,152.652)
plt.xlabel("$t/\mathrm{s}$")
plt.ylabel("$f_z/\mathrm{N}$")

fig.align_labels()

# plt.savefig('exp2.pdf', bbox_inches='tight', pad_inches=0.01)
plt.show()

