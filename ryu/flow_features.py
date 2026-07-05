def extract_features(stat):
    duration = stat.duration_sec if stat.duration_sec > 0 else 1
    packets = stat.packet_count
    bytes_ = stat.byte_count

    bytes_per_sec = bytes_ / duration
    avg_pkt_size = bytes_ / packets if packets > 0 else 0

    protocol = 6  # Assume TCP

    return [
        duration,
        packets,
        bytes_,
        bytes_per_sec,
        avg_pkt_size,
        protocol
    ]
