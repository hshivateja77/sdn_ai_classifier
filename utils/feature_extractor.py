def extract_features_from_flow(stat):

    duration = stat.duration_sec + stat.duration_nsec / 1e9
    packet_count = stat.packet_count
    byte_count = stat.byte_count

    if duration == 0:
        return None

    packet_rate = packet_count / duration
    byte_rate = byte_count / duration
    avg_packet_size = byte_count / max(packet_count, 1)

    # -------- APPROXIMATE ISCX FEATURES --------
    flowpktspersecond = packet_rate
    flowbytespersecond = byte_rate

    mean_flowiat = duration / max(packet_count, 1)
    std_flowiat = 0   # approximation (no real variance available)

    mean_active = duration

    
    protocol = 0
    src_port = 0
    dst_port = 0

    try:
        match = stat.match
        if 'ip_proto' in match:
            protocol = match['ip_proto']
        if 'tcp_src' in match:
            src_port = match['tcp_src']
        if 'tcp_dst' in match:
            dst_port = match['tcp_dst']
    except:
        pass

    return {
        "flow": [
            duration,
            flowpktspersecond,
            flowbytespersecond,
            mean_flowiat,
            std_flowiat,
            mean_active
        ],
        "attack": [
            duration,
            packet_count,
            byte_count,
            packet_rate,
            byte_rate,
            avg_packet_size,
            protocol,
            src_port,
            dst_port
        ]
    }
