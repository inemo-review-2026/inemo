import os, csv, math, statistics, cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

base_path = '../INEMO'
frequency = 1 # gaze estimations per second
width, height = 1280, 720 # screen resolution
stat_dict = {'Median Tobii stability': [], 'Median OpenFace stability': [], 'Median L2CS-Net stability': [], 'Median OpenFace error': [], 'Median L2CS-Net error': []}
plot_dict = {'Plot Tobii': {'x': [], 'y': [], 't': [], 'e': [], 'c': []}, 'Plot OpenFace': {'x': [], 'y': [], 't': [], 'e': [], 'c': []}, 'Plot L2CS-Net': {'x': [], 'y': [], 't': [], 'e': [], 'c': []}}

xlim_min, xlim_max = -100, 1400
ylim_min, ylim_max = -100, 800
xticks = np.arange(xlim_min, xlim_max+1, 100)
yticks = np.arange(ylim_min, ylim_max+1, 100)

def plot_scatter(x, y, color, path):
	plt.clf()
	plt.scatter(x, y, color=color)
	plt.xlim(xlim_min, xlim_max)
	plt.ylim(ylim_min, ylim_max)
	plt.xticks(xticks, rotation=45)
	plt.yticks(yticks)
	plt.gca().invert_yaxis()
	plt.savefig(path)

def plot_heatmap(x, y, path):
	plt.clf()
	x1 = []
	y1 = []
	assert len(x)==len(y)
	for i in range(len(x)):
		if xlim_min<x[i]<xlim_max and ylim_min<y[i]<ylim_max:
			x1.append(x[i])
			y1.append(y[i])
	plt.hist2d(x1+[xlim_min,xlim_max], y1+[ylim_min,ylim_max], bins=(int((xlim_max-xlim_min)/10),int((ylim_max-ylim_min)/10)), cmap=plt.cm.jet)
	plt.xlim(xlim_min, xlim_max)
	plt.ylim(ylim_min, ylim_max)
	plt.xticks(xticks, rotation=45)
	plt.yticks(yticks)
	plt.gca().invert_yaxis()
	plt.gca().add_patch(Rectangle((0,0), width, height, linewidth=2, edgecolor='w', facecolor='none'))
	plt.savefig(path)

def plot_time(time, error, color, path):
	plt.clf()
	plt.scatter(time, error, color=color)
	plt.ylim(0, 2000)
	plt.savefig(path)

def plot_time2(time, error, color, path):
	plt.clf()
	plt.scatter(time, error, color=color)
	plt.ylim(0, 2000)
	plt.savefig(path)

def process_video(video_face_path, video_screen_path, tobii_path, openface_path, video_vis_path):
	map_dict = {} # {f: tobii_x, tobii_y, openface_x, openface_y, l2csnet_x, l2csnet_y}

	# read Tobii
	with open(tobii_path, 'r') as tobii_file:
		tobii_reader = csv.reader(tobii_file, delimiter=';')
		no_header = True
		no_time_offset = True
		for line in tobii_reader:
			if no_header:
				header = {}
				for i in range(len(line)):
					header[line[i]] = i
				no_header = False
			else:
				time = int(frequency*float(line[header['timeTobiiSF']]))
				if no_time_offset:
					time_offset = time
					no_time_offset = False
				time -= time_offset
				tobii_orig_x = line[header['GazePointX']]
				tobii_orig_y = line[header['GazePointY']]
				if time not in map_dict.keys() and tobii_orig_x!='NA' and tobii_orig_y!='NA':
					map_dict[time] = {}
					map_dict[time]['tobii_x'] = int(int(tobii_orig_x)*width/1920)
					map_dict[time]['tobii_y'] = int(int(tobii_orig_y)*height/1080)

	# read OpenFace
	with open(openface_path, 'r') as openface_file:
		openface_reader = csv.reader(openface_file, delimiter=',')
		no_header = True
		for line in openface_reader:
			if no_header:
				header = {}
				for i in range(len(line)):
					header[line[i]] = i
				no_header = False
			else:
				openface_orig_x = line[header['gaze_angle_x']]
				openface_orig_y = line[header['gaze_angle_y']]
				time = int(frequency*float(line[header['timestamp']]))
				if time in map_dict.keys() and openface_orig_x!='0' and openface_orig_y!='0' and set(map_dict[time].keys())>={'tobii_x','tobii_y'} and not set(map_dict[time].keys())>={'openface_x','openface_y','openface_e'}:
					map_dict[time]['openface_x'] = int(1.50*width*(-float(openface_orig_x)+0.35)) # 1.50 +0.35
					map_dict[time]['openface_y'] = int(2.10*height*(float(openface_orig_y)-0.05)) # 2.10 -0.05
					map_dict[time]['openface_e'] = math.sqrt((abs(map_dict[time]['openface_x']-map_dict[time]['tobii_x']))**2+(abs(map_dict[time]['openface_y']-map_dict[time]['tobii_y']))**2)

	# read L2CS-Net
	with open(l2csnet_path, 'r') as openface_file:
		l2csnet_reader = csv.reader(openface_file, delimiter=',')
		no_header = True
		errors = []
		for line in l2csnet_reader:
			if no_header:
				header = {}
				for i in range(len(line)):
					header[line[i]] = i
				no_header = False
			else:
				l2csnet_orig_x = line[header['yaw']]
				l2csnet_orig_y = line[header['pitch']]
				time = int(frequency*float(line[header['timestamp']]))
				if time in map_dict.keys() and set(map_dict[time].keys())>={'tobii_x','tobii_y'} and not set(map_dict[time].keys())>={'l2csnet_x','l2csnet_y','l2csnet_e'}:
					map_dict[time]['l2csnet_x'] = int(1.70*width*(float(l2csnet_orig_x)+0.30)) #   1.70 +0.30
					map_dict[time]['l2csnet_y'] = int(2.15*height*(-float(l2csnet_orig_y)+0.00)) # 2.15 -0.00
					map_dict[time]['l2csnet_e'] = math.sqrt((abs(map_dict[time]['l2csnet_x']-map_dict[time]['tobii_x']))**2+(abs(map_dict[time]['l2csnet_y']-map_dict[time]['tobii_y']))**2)

	scatter_tobii_path = 'scatter_tobii.jpg'
	scatter_openface_path = 'scatter_openface.jpg'
	scatter_l2csnet_path = 'scatter_l2csnet.jpg'
	heatmap_tobii_path = 'heatmap_tobii.jpg'
	heatmap_openface_path = 'heatmap_openface.jpg'
	heatmap_l2csnet_path = 'heatmap_l2csnet.jpg'
	tobii_x = []
	tobii_y = []
	tobii_t = []
	tobii_e = []
	tobii_c = []
	openface_x = []
	openface_y = []
	openface_t = []
	openface_e = []
	openface_c = []
	l2csnet_x = []
	l2csnet_y = []
	l2csnet_t = []
	l2csnet_e = []
	l2csnet_c = []
	for time in sorted(map_dict.keys()):
		if set(map_dict[time].keys())=={'tobii_x','tobii_y','openface_x','openface_y','openface_e','l2csnet_x','l2csnet_y','l2csnet_e'}:
			tobii_x.append(map_dict[time]['tobii_x'])
			tobii_y.append(map_dict[time]['tobii_y'])
			tobii_t.append(int(time/frequency))
			tobii_e.append(0)
			tobii_c.append((0, 1, 0))
			openface_x.append(map_dict[time]['openface_x'])
			openface_y.append(map_dict[time]['openface_y'])
			openface_t.append(int(time/frequency))
			openface_e.append(map_dict[time]['openface_e'])
			openface_c.append((min(1, map_dict[time]['openface_e']/500), 1-min(1, map_dict[time]['openface_e']/500), 0))
			l2csnet_x.append(map_dict[time]['l2csnet_x'])
			l2csnet_y.append(map_dict[time]['l2csnet_y'])
			l2csnet_t.append(int(time/frequency))
			l2csnet_e.append(map_dict[time]['l2csnet_e'])
			l2csnet_c.append((min(1, map_dict[time]['l2csnet_e']/500), 1-min(1, map_dict[time]['l2csnet_e']/500), 0))
		
	methods = {'OpenFace': (openface_t, openface_e, openface_c), 'L2CS-Net': (l2csnet_t, l2csnet_e, l2csnet_c)}
	for method in methods.keys():
		t, e, c = methods[method]
		assert len(t)==len(e)==len(c)
		stat_dict['Median '+method+' error'].append(statistics.median(e))
		plot_time(t, e, c, video_vis_path.replace('.mp4', '_'+method+'.jpg'))
	window_size = 10 # i-10,...,i,...,i+10
	methods = {'Tobii': (tobii_x, tobii_y, tobii_t, tobii_e, tobii_c), 'OpenFace': (openface_x, openface_y, openface_t, openface_e, openface_c), 'L2CS-Net': (l2csnet_x, l2csnet_y, l2csnet_t, l2csnet_e, l2csnet_c)}
	for method in methods.keys():
		x, y, t, e, c = methods[method]
		assert len(x)==len(y)==len(t)==len(e)==len(c)
		stabilities = []
		for i in range(len(x)):
			if window_size<=i<=len(x)-window_size:
				window_x = []
				window_y = []
				for j in range(i-window_size, i+window_size):
					window_x.append(x[j])
					window_y.append(y[j])
				stabilities.append(math.sqrt(np.var(window_x)+np.var(window_y)))
		stat_dict['Median '+method+' stability'].append(statistics.median(stabilities))
		plot_dict['Plot '+method]['x'] += x
		plot_dict['Plot '+method]['y'] += y
		plot_dict['Plot '+method]['t'] += t
		plot_dict['Plot '+method]['e'] += e
		plot_dict['Plot '+method]['c'] += c

	# visualize on screen
	#video_in = cv2.VideoCapture(video_screen_path)
	#fps = float(video_in.get(cv2.CAP_PROP_FPS))
	#assert width==int(video_in.get(cv2.CAP_PROP_FRAME_WIDTH))
	#assert height==int(video_in.get(cv2.CAP_PROP_FRAME_HEIGHT))
	#video_out = cv2.VideoWriter(video_vis_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
	#f = 0
	#openface_ex = 0
	#openface_ey = 0
	#l2csnet_ex = 0
	#l2csnet_ey = 0
	#success, frame = video_in.read()
	#if not success:
	#	print('!!! Error reading video %s !!!'%video_screen_path)
	#while success:
	#	f += 1
	#	time = int(frequency*float(f)/fps)
	#	if time in map_dict.keys() and set(map_dict[time].keys())>={'tobii_x','tobii_y','openface_x','openface_y','openface_e','l2csnet_x','l2csnet_y','l2csnet_e'}:
	#		frame = cv2.circle(frame, center=(map_dict[time]['tobii_x'], map_dict[time]['tobii_y']), radius=7, color=(0, 255, 0), thickness=-1) # tobii is green
	#		frame = cv2.circle(frame, center=(map_dict[time]['openface_x'], map_dict[time]['openface_y']), radius=7, color=(255, 0, 0), thickness=-1) # openface is blue
	#		frame = cv2.circle(frame, center=(map_dict[time]['l2csnet_x'], map_dict[time]['l2csnet_y']), radius=7, color=(0, 0, 255), thickness=-1) # l2csnet is red
	#	video_out.write(frame)
	#	success, frame = video_in.read()
	#	#if time==752: # break after first 75.2 seconds
	#	#	break
	#video_in.release()
	#video_out.release()

for i in range(100): # 100
	if i in [28]: # 28
		continue
	p = 'P'+str(i).zfill(2)
	video_face_path = os.path.join(base_path, 'video_face', p+'_Calibration_full_face.mp4')
	if os.path.isfile(video_face_path):
		video_screen_path = os.path.join(base_path, 'video_screen', p+'_Calibration_full_face.mp4')
		tobii_path = os.path.join(base_path, 'Tobii', p+'_Calibration_Tobii.csv')
		openface_path = os.path.join(base_path, 'OpenFace', p+'_Calibration_full_face.csv')
		l2csnet_path = os.path.join(base_path, 'L2CS-Net', p+'_Calibration_full_face.csv')
		video_vis_path = os.path.join(base_path, 'visualization', p+'_Calibration_full_screen.mp4')
		process_video(video_face_path, video_screen_path, tobii_path, openface_path, video_vis_path)

print(len(stat_dict['Median Tobii stability']))
for desc in stat_dict.keys():
	print(desc+':', statistics.median(stat_dict[desc]))

for desc in plot_dict.keys():
	method = desc.split(' ')[1]
	plot_heatmap(plot_dict[desc]['x'], plot_dict[desc]['y'], 'heatmap_'+method+'.jpg')
	#plot_scatter(plot_dict[desc]['x'], plot_dict[desc]['y'], plot_dict[desc]['c'], 'scatter_'+method+'.jpg')
	plot_time2(plot_dict[desc]['t'], plot_dict[desc]['e'], plot_dict[desc]['c'], 'time2_'+method+'.jpg')
