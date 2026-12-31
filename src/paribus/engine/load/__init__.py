"""The load a pipeline faces: when recordings arrive and how long they last.

Cost per request says nothing about a fleet. To say how many GPUs a pipeline needs at
peak, paribus first needs the traffic shape: arrival times and durations of the real
input (architecture section 8, load profile). `arrivals` reads that shape from the
user's logs or records; the profile and the GPU sizing build on it.
"""
